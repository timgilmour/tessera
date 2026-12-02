//! The views' state: the transcript and the flags.

use crate::compose::{Compose, Typed};
use crate::steps::Steps;
use crate::{Msg, blocks};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tern_sdk::ui::{self, Side, Tone};
use tern_sdk::{Input, Node, View, nodes};
use tessera_engine::progress::Event;
use tessera_tasks::task::Value;

/// The chat editor's node id: `dock`, `composer`, `ed` keys.
pub(crate) const EDITOR: &str = "dock.composer.ed";

/// One part of the transcript.
pub(crate) enum Block {
    Steps(Steps),
    Answer(String),
    Records(Vec<Value>),
    /// A file the task wrote. `blob` holds its preview.
    File {
        path: PathBuf,
        blob: Option<Result<String, ()>>,
    },
    Note(String),
    /// A command waiting for a yes or no.
    Ask {
        command: String,
        answer: Option<bool>,
    },
    /// A line the person sent in a chat.
    User(String),
    /// A result with its own view.
    Shown(Node<Msg>),
}

/// A block and its last built node.
struct Entry {
    block: Block,
    /// `None` when a reducer changed the block.
    built: Option<Node<Msg>>,
}

/// The surface the person works in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Mode {
    #[default]
    Flow,
    Chat,
}

/// One chat answer's pieces and when they came.
struct Pace {
    first: Duration,
    last: Duration,
    /// Pieces streamed. A piece is about one token.
    pieces: usize,
}

impl Pace {
    /// Pieces a second from the first piece to the last.
    fn rate(&self) -> f64 {
        let secs = self.last.saturating_sub(self.first).as_secs_f64();
        match secs > 0.0 {
            true => self.pieces as f64 / secs,
            false => 0.0,
        }
    }
}

/// The transcript, and the flags the UI loop reads.
#[derive(Default)]
pub(crate) struct State {
    entries: Vec<Entry>,
    /// The index of the last `Ask` block.
    ask: Option<usize>,
    /// The command returned.
    pub(crate) done: bool,
    /// The person asked to stop.
    pub(crate) quit: bool,
    /// The command asked to close the views.
    pub(crate) leave: bool,
    /// The views closed after `leave`.
    pub(crate) closed: bool,
    /// The connection failed.
    pub(crate) dead: bool,
    pub(crate) mode: Mode,
    /// The chat's blocks: the first, and the end once over.
    chat: Option<(usize, Option<usize>)>,
    compose: Compose,
    turns: usize,
    /// A sent line for `turn`. `Some(None)` ends the chat.
    typed: Option<Option<String>>,
    /// The editor asked for the keys back.
    pub(crate) refocus: bool,
    /// The latest chat answer's pace.
    pace: Option<Pace>,
}

impl State {
    /// The last block, marked changed.
    fn last(&mut self) -> Option<&mut Block> {
        let entry = self.entries.last_mut()?;
        entry.built = None;
        Some(&mut entry.block)
    }

    /// Pushes a `Shown` result.
    pub(crate) fn show(&mut self, node: Node<Msg>, now: Duration) {
        self.push(Block::Shown(node), now);
    }

    /// Pushes `block`, settling a `Steps` group before it.
    fn push(&mut self, block: Block, now: Duration) {
        if let Some(Block::Steps(steps)) = self.last() {
            steps.settle(now);
        }
        self.entries.push(Entry { block, built: None });
    }

    /// One progress event. A known step updates its own group.
    pub(crate) fn report(&mut self, event: &Event, now: Duration) {
        for entry in self.entries.iter_mut().rev() {
            if let Block::Steps(steps) = &mut entry.block
                && steps.owns(event)
            {
                entry.built = None;
                return steps.apply(event, now);
            }
        }
        if let Some(Block::Steps(steps)) = self.last() {
            return steps.apply(event, now);
        }
        let mut steps = Steps::default();
        steps.apply(event, now);
        self.push(Block::Steps(steps), now);
    }

    /// Answer text, as it comes. Chat answers count pace.
    pub(crate) fn text(&mut self, piece: &str, now: Duration) {
        if self.mode == Mode::Chat {
            let pace = self.pace.get_or_insert(Pace {
                first: now,
                last: now,
                pieces: 0,
            });
            pace.pieces += 1;
            pace.last = now;
        }
        if let Some(Block::Answer(text)) = self.last() {
            return text.push_str(piece);
        }
        self.push(Block::Answer(piece.into()), now);
    }

    pub(crate) fn record(&mut self, record: Value, now: Duration) {
        if let Some(Block::Records(records)) = self.last() {
            return records.push(record);
        }
        self.push(Block::Records(vec![record]), now);
    }

    pub(crate) fn file(&mut self, path: &Path, now: Duration) {
        let path = path.to_owned();
        self.push(Block::File { path, blob: None }, now);
    }

    /// A warning stands alone. Other notes join a `Steps` group.
    pub(crate) fn note(&mut self, text: &str, now: Duration) {
        if text.starts_with("warning") {
            return self.push(Block::Note(text.into()), now);
        }
        let tail = self
            .entries
            .iter_mut()
            .rev()
            .find(|e| !matches!(e.block, Block::Note(_)));
        if let Some(entry) = tail
            && let Block::Steps(steps) = &mut entry.block
        {
            entry.built = None;
            return steps.fact(text);
        }
        // The steps that follow join this note's group.
        let mut steps = Steps::default();
        steps.fact(text);
        self.push(Block::Steps(steps), now);
    }

    /// Pushes an `Ask` for `command`.
    pub(crate) fn ask(&mut self, command: &str, now: Duration) {
        let command = command.into();
        self.push(
            Block::Ask {
                command,
                answer: None,
            },
            now,
        );
        self.ask = Some(self.entries.len() - 1);
    }

    /// The answer to the last `Ask`, once given.
    pub(crate) fn answer(&self) -> Option<bool> {
        match self.entries[self.ask?].block {
            Block::Ask { answer, .. } => answer,
            _ => unreachable!("`ask` indexes an `Ask` block"),
        }
    }

    /// One key or control event.
    pub(crate) fn input(&mut self, input: Input<Msg>, now: Duration) {
        if let Input::Key(key) = &input
            && key.is("ctrl+c")
        {
            self.quit = true;
        } else if self.ask.is_some() && self.answer().is_none() {
            self.reply(&input);
        } else if let Input::Msg(Msg::Focus, _) = &input {
            self.refocus = true;
        } else if let Input::Key(key) = &input
            && self.mode == Mode::Chat
            && let Some(typed) = self.compose.key(key)
        {
            self.send(typed, now);
        }
    }

    /// Answers the waiting `Ask` from a key or a button.
    fn reply(&mut self, input: &Input<Msg>) {
        let allow = match input {
            Input::Key(k) if k.is("enter") || k.is("y") => true,
            Input::Key(k) if k.is("escape") || k.is("n") => false,
            Input::Msg(Msg::Allow, _) => true,
            Input::Msg(Msg::Deny, _) => false,
            _ => return,
        };
        let entry = &mut self.entries[self.ask.expect("an ask waits")];
        if let Block::Ask { answer, .. } = &mut entry.block {
            *answer = Some(allow);
            entry.built = None;
        }
    }

    /// Waits for a line. The first wait opens the chat.
    pub(crate) fn begin_turn(&mut self) {
        if self.chat.is_none() {
            self.chat = Some((self.entries.len(), None));
            self.mode = Mode::Chat;
        }
        self.compose.waiting = true;
    }

    /// The sent line. `Some(None)` ends the chat.
    pub(crate) fn take_turn(&mut self) -> Option<Option<String>> {
        self.typed.take()
    }

    /// Hands a sent line or the chat's end to `turn`.
    fn send(&mut self, typed: Typed, now: Duration) {
        self.compose.waiting = false;
        match typed {
            Typed::Line(line) => {
                self.turns += 1;
                self.push(Block::User(line.clone()), now);
                self.typed = Some(Some(line));
                self.pace = None;
            }
            Typed::End => {
                self.end_chat(now);
                self.typed = Some(None);
            }
        }
    }

    /// Closes an open chat, noting its turns.
    pub(crate) fn end_chat(&mut self, now: Duration) {
        let Some((_, to @ None)) = &mut self.chat else {
            return;
        };
        *to = Some(self.entries.len());
        self.mode = Mode::Flow;
        let turns = turns(self.turns);
        self.push(Block::Note(format!("chat ended: {turns}")), now);
    }

    /// The command returned: settles the steps.
    pub(crate) fn finish(&mut self, now: Duration) {
        if let Some(Block::Steps(steps)) = self.last() {
            steps.settle(now);
        }
        self.done = true;
    }

    /// Image files without a preview yet: index, path, mime.
    pub(crate) fn previews(&self) -> Vec<(usize, PathBuf, &'static str)> {
        let mut out = Vec::new();
        for (index, entry) in self.entries.iter().enumerate() {
            if let Block::File { path, blob: None } = &entry.block
                && let Some(mime) = mime(path)
            {
                out.push((index, path.clone(), mime));
            }
        }
        out
    }

    /// Stores the preview of the `File` block at `index`.
    pub(crate) fn preview(&mut self, index: usize, blob: Result<String, ()>) {
        let entry = &mut self.entries[index];
        let Block::File { blob: slot, .. } = &mut entry.block else {
            unreachable!("`previews` gives only `File` blocks");
        };
        *slot = Some(blob);
        entry.built = None;
    }

    /// Whether the transcript has no blocks.
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The flow view. Rebuilds only changed blocks and open steps.
    pub(crate) fn view(&mut self, now: Duration) -> View<Msg> {
        // An open chat draws on its own surface.
        let (hidden, ended) = match self.chat {
            Some((from, Some(to))) => (0..0, from..to),
            Some((from, None)) => (from..self.entries.len(), 0..0),
            None => (0..0, 0..0),
        };
        let mut nodes = Vec::with_capacity(self.entries.len());
        for (i, entry) in self.entries.iter_mut().enumerate() {
            if hidden.contains(&i) {
                continue;
            }
            let ticking = matches!(&entry.block, Block::Steps(s) if !s.is_settled());
            let node = match &entry.built {
                Some(node) if !ticking => node.clone(),
                _ => {
                    let node = match ended.contains(&i) {
                        true => blocks::chat(&entry.block, now),
                        false => blocks::view(&entry.block, now),
                    };
                    let node = node.key(format!("b{i}"));
                    entry.built = Some(node.clone());
                    node
                }
            };
            nodes.push(node);
        }
        View::new().main(nodes)
    }

    /// The chat view: its blocks, then the editor and status.
    pub(crate) fn chat_view(&self, now: Duration) -> View<Msg> {
        let (from, _) = self.chat.expect("a chat view needs a chat");
        let mut main = ui::col();
        for (i, entry) in self.entries.iter().enumerate().skip(from) {
            main = main.child(blocks::chat(&entry.block, now).key(format!("b{i}")));
        }
        let editor = ui::editor()
            .key("ed")
            .text(self.compose.draft())
            .cursor(self.compose.cursor_utf16())
            .placeholder("Message (Enter sends, Esc ends)")
            .on_focus(Msg::Focus);
        let mut status = ui::status()
            .key("bar")
            .prop("composerPart", "bar")
            .child(ui::seg("tesserax chat"));
        if let Some(pace) = &self.pace {
            status = status.child(self.pace_seg(pace, now));
        }
        let status = status.child(ui::seg(turns(self.turns)).side(Side::Right));
        // Tern folds a marked composer while the pane is unfocused.
        let composer = ui::col()
            .key("composer")
            .prop("composerPart", "composer")
            .children(nodes![editor, status]);
        View::new().main(main).dock(nodes![composer])
    }

    /// The answer's tokens and speed: live while it streams.
    fn pace_seg(&self, pace: &Pace, now: Duration) -> ui::Seg<Msg> {
        let rate = pace.rate();
        let pieces = pace.pieces;
        if self.compose.waiting {
            return ui::seg(format!("{pieces} tokens · {rate:.1} tok/s")).tone(Tone::Muted);
        }
        let secs = now.saturating_sub(pace.first).as_secs_f64();
        let text = format!("generating · {pieces} tokens · {rate:.1} tok/s · {secs:.1} s");
        ui::seg(text).tone(Tone::Accent)
    }
}

/// `1 turn`, `2 turns`.
fn turns(n: usize) -> String {
    match n {
        1 => "1 turn".to_owned(),
        n => format!("{n} turns"),
    }
}

/// The mime of a file Tern can preview.
fn mime(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        "gif" => Some("image/gif"),
        _ => None,
    }
}
