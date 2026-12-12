//! A log view: monospace, read-only, the last MAX_LINES lines, following new output while scrolled to the end.

use gtk::prelude::*;
use launcher_core::Event;

const MAX_LINES: i32 = 20_000;

#[derive(Clone)]
pub struct LogView {
    pub widget: gtk::ScrolledWindow,
    buffer: gtk::TextBuffer,
}

impl LogView {
    pub fn new(min_height: i32) -> Self {
        let buffer = gtk::TextBuffer::new(None);
        let view = gtk::TextView::builder()
            .buffer(&buffer)
            .editable(false)
            .cursor_visible(false)
            .monospace(true)
            .wrap_mode(gtk::WrapMode::WordChar)
            .top_margin(6)
            .bottom_margin(6)
            .left_margin(8)
            .right_margin(8)
            .build();
        let widget = gtk::ScrolledWindow::builder()
            .child(&view)
            .vexpand(true)
            .min_content_height(min_height)
            .build();
        widget.add_css_class("card");
        Self { widget, buffer }
    }

    pub fn append(&self, text: &str) {
        let adj = self.widget.vadjustment();
        let following = adj.value() >= adj.upper() - adj.page_size() - 8.0;
        let mut end = self.buffer.end_iter();
        self.buffer.insert(&mut end, text);
        let lines = self.buffer.line_count();
        if lines > MAX_LINES {
            if let Some(mut cut) = self.buffer.iter_at_line(lines - MAX_LINES) {
                let mut start = self.buffer.start_iter();
                self.buffer.delete(&mut start, &mut cut);
            }
        }
        if following {
            gtk::glib::idle_add_local_once(move || adj.set_value(adj.upper() - adj.page_size()));
        }
    }

    pub fn clear(&self) {
        self.buffer.set_text("");
    }

    pub fn event(&self, event: &Event) {
        match event {
            Event::Started { program, args } => {
                let args: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
                self.append(&format!("$ {} {}\n", program.to_string_lossy(), args.join(" ")));
            }
            Event::Output { bytes, .. } => self.append(&String::from_utf8_lossy(bytes)),
        }
    }
}
