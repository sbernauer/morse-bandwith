use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use clap::Parser;
use futures_util::StreamExt;
use ratatui::{
    Frame,
    crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers},
    layout::{Constraint, Layout},
    style::{Color, Modifier, Style},
    symbols::Marker,
    text::{Line, Span},
    widgets::{Axis, Block, Borders, Chart, Dataset, Gauge, GraphType, Paragraph},
};
use reqwest::Client;
use tokio::{
    sync::{mpsc, watch},
    time::{interval, sleep},
};

/// How many of the most recent characters the chart window spans. The actual
/// time width adapts to `--unit`, since real beeps run minutes long.
const CHART_CHARS: usize = 3;
/// How often we sample throughput for the chart.
const SAMPLE_INTERVAL: Duration = Duration::from_millis(250);
/// Safety cap on retained samples so a pathologically wide window can't grow
/// memory without bound (~9h at SAMPLE_INTERVAL).
const MAX_SAMPLES: usize = 128_000;

/// Elapsed time (seconds) at which the chart's visible window begins: the start
/// of the oldest of the last `CHART_CHARS` characters, or the first character
/// (or 0) if fewer than that have been sent.
fn window_start(char_starts: &[f64]) -> f64 {
    let n = char_starts.len();
    if n == 0 {
        0.0
    } else {
        char_starts[n - n.min(CHART_CHARS)]
    }
}

/// Generate highly fluctuating download traffic that spells out a message in
/// morse code on a throughput graph: full speed = beep, idle = silence.
#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    /// Text to transmit as morse code.
    text: String,

    /// Number of parallel connections used while "beeping" (full speed).
    ///
    /// Note: a couple of TCP streams will rarely saturate a 40G link; crank
    /// this up if you want to fill the pipe.
    #[arg(short, long, default_value_t = 2)]
    connections: usize,

    /// Duration of one morse "unit" == a short beep (dit). Everything else is
    /// derived from it: dah = 3 units, intra-char gap = 1, char gap = 3,
    /// word gap = 7 (standard PARIS timing).
    #[arg(short, long, default_value = "5s", value_parser = humantime::parse_duration)]
    unit: Duration,

    /// URL of the file to download in a loop to generate traffic.
    #[arg(long, default_value = "http://speedtest.belwue.net/1G")]
    url: String,
}

/// A single scheduled segment of the transmission.
#[derive(Clone, Copy, Debug)]
enum Segment {
    /// Full speed. `long` == dah (3 units), otherwise dit (1 unit).
    /// `char_index` points at the character being sent in the message;
    /// `element_index` is the position of this dit/dah within that char's code.
    Beep {
        long: bool,
        char_index: usize,
        element_index: usize,
    },
    /// Silence for `units` units.
    Gap { units: u32, label: &'static str },
}

/// State shared between the worker/sampler/controller tasks and the UI.
#[derive(Default)]
struct App {
    message: Vec<char>,
    current_char: Option<usize>,
    /// Position of the active dit/dah within the current character's code.
    current_element: Option<usize>,
    element_label: String,
    high: bool,
    gbit: f64,
    /// (elapsed seconds, Gbit/s) samples for the chart.
    samples: VecDeque<(f64, f64)>,
    /// Elapsed seconds at which each transmitted character began; used to size
    /// the chart's time window to the last few characters.
    char_starts: Vec<f64>,
    done: bool,
}

type Shared = Arc<Mutex<App>>;

/// Map a single (already upper-cased) character to its morse code, or `None`
/// if we don't know how to send it.
fn morse(c: char) -> Option<&'static str> {
    Some(match c {
        'A' => ".-",
        'B' => "-...",
        'C' => "-.-.",
        'D' => "-..",
        'E' => ".",
        'F' => "..-.",
        'G' => "--.",
        'H' => "....",
        'I' => "..",
        'J' => ".---",
        'K' => "-.-",
        'L' => ".-..",
        'M' => "--",
        'N' => "-.",
        'O' => "---",
        'P' => ".--.",
        'Q' => "--.-",
        'R' => ".-.",
        'S' => "...",
        'T' => "-",
        'U' => "..-",
        'V' => "...-",
        'W' => ".--",
        'X' => "-..-",
        'Y' => "-.--",
        'Z' => "--..",
        '0' => "-----",
        '1' => ".----",
        '2' => "..---",
        '3' => "...--",
        '4' => "....-",
        '5' => ".....",
        '6' => "-....",
        '7' => "--...",
        '8' => "---..",
        '9' => "----.",
        '.' => ".-.-.-",
        ',' => "--..--",
        '?' => "..--..",
        '/' => "-..-.",
        '=' => "-...-",
        '+' => ".-.-.",
        '-' => "-....-",
        _ => return None,
    })
}

/// Turn a message into a flat schedule of beeps and gaps using standard PARIS
/// timing. `char_index` on each beep refers to the position in `message`.
fn build_schedule(message: &[char]) -> Vec<Segment> {
    let mut schedule = Vec::new();
    let mut emitted_any = false;
    let mut pending_word_gap = false;

    for (idx, &c) in message.iter().enumerate() {
        if c.is_whitespace() {
            // Only turns into a word gap once another sendable char follows.
            pending_word_gap = emitted_any;
            continue;
        }

        let Some(code) = morse(c.to_ascii_uppercase()) else {
            eprintln!("warning: skipping unsupported character {c:?}");
            continue;
        };

        if emitted_any {
            schedule.push(if pending_word_gap {
                Segment::Gap {
                    units: 7,
                    label: "word gap",
                }
            } else {
                Segment::Gap {
                    units: 3,
                    label: "char gap",
                }
            });
        }
        pending_word_gap = false;
        emitted_any = true;

        for (ei, element) in code.chars().enumerate() {
            if ei > 0 {
                schedule.push(Segment::Gap {
                    units: 1,
                    label: "elem gap",
                });
            }
            schedule.push(Segment::Beep {
                long: element == '-',
                char_index: idx,
                element_index: ei,
            });
        }
    }

    schedule
}

/// One connection. Downloads at full speed while `state` is high, discards the
/// bytes (counting them), and stops the instant `state` goes low. Loops the
/// file forever and reconnects on errors.
async fn worker(client: Client, url: String, mut rx: watch::Receiver<bool>, counter: Arc<AtomicU64>) {
    loop {
        // Wait until we're told to beep. `borrow_and_update` marks the current
        // value seen so the next `changed()` waits for the *next* flip.
        while !*rx.borrow_and_update() {
            // Err == sender dropped == time to shut down.
            if rx.changed().await.is_err() {
                return;
            }
        }

        let response = match client.get(&url).send().await {
            Ok(resp) => resp,
            Err(_) => {
                sleep(Duration::from_millis(100)).await;
                continue;
            }
        };

        let mut stream = response.bytes_stream();
        loop {
            tokio::select! {
                // The schedule flipped us low (or is shutting down): drop the
                // in-flight response immediately for a sharp falling edge.
                changed = rx.changed() => {
                    if changed.is_err() || !*rx.borrow_and_update() {
                        break;
                    }
                }
                chunk = stream.next() => match chunk {
                    Some(Ok(bytes)) => {
                        counter.fetch_add(bytes.len() as u64, Ordering::Relaxed);
                    }
                    // File finished or errored: restart from the top (loops the file).
                    Some(Err(_)) | None => break,
                },
            }
        }
    }
}

/// Samples the byte counter periodically and feeds the chart history.
async fn sampler(counter: Arc<AtomicU64>, app: Shared, start: Instant) {
    let mut last_bytes = 0u64;
    let mut last_at = start;
    let mut ticker = interval(SAMPLE_INTERVAL);
    ticker.tick().await; // first tick is immediate

    loop {
        ticker.tick().await;
        let now = Instant::now();
        let bytes = counter.load(Ordering::Relaxed);
        let dt = now.duration_since(last_at).as_secs_f64();
        let gbit = if dt > 0.0 {
            ((bytes - last_bytes) as f64 * 8.0) / 1e9 / dt
        } else {
            0.0
        };
        last_bytes = bytes;
        last_at = now;

        let elapsed = now.duration_since(start).as_secs_f64();
        let mut a = app.lock().unwrap();
        a.gbit = gbit;
        a.samples.push_back((elapsed, gbit));

        // Keep only what the chart can show (the current window), plus a hard
        // safety cap — so the visible axis is never partly empty.
        let cutoff = window_start(&a.char_starts);
        while a.samples.len() > 2 && a.samples.front().is_some_and(|&(t, _)| t < cutoff) {
            a.samples.pop_front();
        }
        while a.samples.len() > MAX_SAMPLES {
            a.samples.pop_front();
        }
    }
}

/// Plays the morse schedule: drives the on/off signal and updates the UI state.
async fn controller(
    schedule: Vec<Segment>,
    unit: Duration,
    tx: watch::Sender<bool>,
    app: Shared,
    start: Instant,
) {
    let mut last_char: Option<usize> = None;
    for segment in schedule {
        let (high, units, label, beep) = match segment {
            Segment::Beep { long: false, char_index, element_index } => {
                (true, 1, "· dit", Some((char_index, element_index)))
            }
            Segment::Beep { long: true, char_index, element_index } => {
                (true, 3, "– dah", Some((char_index, element_index)))
            }
            Segment::Gap { units, label } => (false, units, label, None),
        };

        {
            let mut a = app.lock().unwrap();
            a.high = high;
            a.element_label = label.to_string();
            if let Some((ci, ei)) = beep {
                // Record when each new character starts so the chart can size
                // its window to the last few characters.
                if last_char != Some(ci) {
                    a.char_starts.push(start.elapsed().as_secs_f64());
                    last_char = Some(ci);
                }
                a.current_char = Some(ci);
                a.current_element = Some(ei);
            }
        }
        let _ = tx.send(high);

        sleep(unit * units).await;
    }

    {
        let mut a = app.lock().unwrap();
        a.high = false;
        a.done = true;
        a.element_label = "done".to_string();
    }
    let _ = tx.send(false);
}

/// Formats a duration as `mm:ss` (or `h:mm:ss` past an hour).
fn fmt_duration(d: Duration) -> String {
    let secs = d.as_secs();
    let (h, m, s) = (secs / 3600, (secs % 3600) / 60, secs % 60);
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

/// Renders the whole UI for one frame.
fn ui(frame: &mut Frame, app: &App, start: Instant, total: Duration) {
    let chunks = Layout::vertical([
        Constraint::Length(4), // message + morse
        Constraint::Length(3), // status
        Constraint::Length(3), // progress
        Constraint::Min(5),    // chart
    ])
    .split(frame.area());

    // --- message with the current character highlighted ---
    let highlight = Style::new()
        .fg(Color::Black)
        .bg(Color::Yellow)
        .add_modifier(Modifier::BOLD | Modifier::UNDERLINED);
    let message_spans: Vec<Span> = app
        .message
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let s = c.to_string();
            if Some(i) == app.current_char {
                Span::styled(s, highlight)
            } else {
                Span::raw(s)
            }
        })
        .collect();

    // --- morse of the current character, active element marked in red ---
    let mut morse_spans = vec![Span::styled(
        "morse: ",
        Style::new().fg(Color::DarkGray),
    )];
    let code = app
        .current_char
        .and_then(|ci| app.message.get(ci))
        .and_then(|&c| morse(c.to_ascii_uppercase()));
    if let Some(code) = code {
        for (i, element) in code.chars().enumerate() {
            if i > 0 {
                morse_spans.push(Span::raw(" "));
            }
            let glyph = if element == '-' { "–" } else { "·" };
            let style = if Some(i) == app.current_element {
                Style::new().fg(Color::Red).add_modifier(Modifier::BOLD)
            } else {
                Style::new().fg(Color::Gray)
            };
            morse_spans.push(Span::styled(glyph, style));
        }
    }

    let message = Paragraph::new(vec![Line::from(message_spans), Line::from(morse_spans)])
        .block(Block::default().borders(Borders::ALL).title(" Message "));
    frame.render_widget(message, chunks[0]);

    // --- status line ---
    let (state_text, state_color) = if app.done {
        ("DONE", Color::Cyan)
    } else if app.high {
        ("HIGH", Color::Green)
    } else {
        ("low", Color::DarkGray)
    };
    let elapsed = start.elapsed().min(total);
    let remaining = total.saturating_sub(elapsed);
    let status = Paragraph::new(Line::from(vec![
        Span::raw(" element: "),
        Span::styled(
            format!("{:<8}", app.element_label),
            Style::new().add_modifier(Modifier::BOLD),
        ),
        Span::raw("  state: "),
        Span::styled(
            format!("{state_text:<4}"),
            Style::new().fg(state_color).add_modifier(Modifier::BOLD),
        ),
        Span::raw("  now: "),
        Span::styled(
            format!("{:6.2} Gbit/s", app.gbit),
            Style::new().fg(Color::LightGreen),
        ),
        Span::raw("  elapsed: "),
        Span::styled(fmt_duration(elapsed), Style::new().fg(Color::White)),
        Span::raw("  remaining: "),
        Span::styled(fmt_duration(remaining), Style::new().fg(Color::White)),
    ]))
    .block(Block::default().borders(Borders::ALL).title(" Status "));
    frame.render_widget(status, chunks[1]);

    // --- progress bar ---
    let ratio = if total.is_zero() {
        1.0
    } else {
        (elapsed.as_secs_f64() / total.as_secs_f64()).clamp(0.0, 1.0)
    };
    let progress = Gauge::default()
        .block(Block::default().borders(Borders::ALL).title(" Progress "))
        .gauge_style(Style::new().fg(Color::Green).bg(Color::Black))
        .label(format!(
            "{:.0}%  ({} / {})",
            ratio * 100.0,
            fmt_duration(elapsed),
            fmt_duration(total),
        ))
        .ratio(ratio);
    frame.render_widget(progress, chunks[2]);

    // --- throughput chart (oscilloscope view) ---
    // Window spans the last CHART_CHARS characters, from the start of the
    // oldest one in view up to now — so it widens with `--unit`.
    let now = app.samples.back().map(|&(t, _)| t).unwrap_or(0.0);
    let x_min = window_start(&app.char_starts);
    let x_max = now.max(x_min + 1.0);

    let points: Vec<(f64, f64)> = app
        .samples
        .iter()
        .filter(|&&(t, _)| t >= x_min)
        .copied()
        .collect();

    let peak = points.iter().map(|&(_, y)| y).fold(0.0_f64, f64::max);
    let y_max = (peak * 1.2).max(1.0);

    let datasets = vec![
        Dataset::default()
            .name("Gbit/s")
            .marker(Marker::Braille)
            .graph_type(GraphType::Line)
            .style(Style::new().fg(Color::Green))
            .data(&points),
    ];

    let chart = Chart::new(datasets)
        .block(Block::default().borders(Borders::ALL).title(" Throughput "))
        .x_axis(
            Axis::default()
                .style(Style::new().fg(Color::DarkGray))
                .bounds([x_min, x_max])
                .labels([format!("{x_min:.0}s"), format!("{x_max:.0}s")]),
        )
        .y_axis(
            Axis::default()
                .style(Style::new().fg(Color::DarkGray))
                .bounds([0.0, y_max])
                .labels([
                    "0".to_string(),
                    format!("{:.0}", y_max / 2.0),
                    format!("{y_max:.0}"),
                ]),
        );
    frame.render_widget(chart, chunks[3]);
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();

    let message: Vec<char> = args.text.chars().collect();
    let schedule = build_schedule(&message);
    anyhow::ensure!(
        !schedule.is_empty(),
        "nothing to send: no supported characters in the input text"
    );

    // Total transmission time, for the elapsed/remaining display.
    let total_units: u32 = schedule
        .iter()
        .map(|seg| match seg {
            Segment::Beep { long: true, .. } => 3,
            Segment::Beep { long: false, .. } => 1,
            Segment::Gap { units, .. } => *units,
        })
        .sum();
    let total = args.unit * total_units;

    let client = Client::builder()
        .build()
        .context("failed to build HTTP client")?;

    let app: Shared = Arc::new(Mutex::new(App {
        message,
        element_label: "idle".to_string(),
        ..Default::default()
    }));
    let counter = Arc::new(AtomicU64::new(0));
    let start = Instant::now();
    let (tx, _rx) = watch::channel(false);

    // Background tasks: connections, throughput sampler, morse controller.
    let mut tasks = Vec::with_capacity(args.connections + 2);
    for _ in 0..args.connections {
        tasks.push(tokio::spawn(worker(
            client.clone(),
            args.url.clone(),
            tx.subscribe(),
            counter.clone(),
        )));
    }
    tasks.push(tokio::spawn(sampler(counter.clone(), app.clone(), start)));
    tasks.push(tokio::spawn(controller(
        schedule,
        args.unit,
        tx.clone(),
        app.clone(),
        start,
    )));
    drop(tx); // only the controller's clone keeps the signal alive now

    // Input on a blocking thread, forwarded into the async loop.
    let (input_tx, mut input_rx) = mpsc::unbounded_channel::<KeyEvent>();
    std::thread::spawn(move || {
        while let Ok(ev) = event::read() {
            if let Event::Key(key) = ev
                && key.kind == KeyEventKind::Press
                && input_tx.send(key).is_err()
            {
                break;
            }
        }
    });

    let mut terminal = ratatui::init();
    let mut frames = interval(Duration::from_millis(50));
    let result = loop {
        tokio::select! {
            _ = frames.tick() => {
                let done = {
                    let snapshot = app.lock().unwrap();
                    if let Err(e) = terminal.draw(|f| ui(f, &snapshot, start, total)) {
                        break Err(e).context("failed to draw frame");
                    }
                    snapshot.done
                };
                // Render one final frame showing the completed trace, then exit.
                if done {
                    break Ok(());
                }
            }
            key = input_rx.recv() => {
                match key {
                    Some(k) if is_quit(&k) => break Ok(()),
                    Some(_) => {}
                    None => break Ok(()),
                }
            }
        }
    };
    ratatui::restore();

    for t in tasks {
        t.abort();
    }

    result
}

/// Quit on `q`, `Esc`, or `Ctrl-C`.
fn is_quit(key: &KeyEvent) -> bool {
    matches!(key.code, KeyCode::Char('q') | KeyCode::Esc)
        || (key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL))
}
