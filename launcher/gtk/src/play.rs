//! Play: the launch, the player's protections (memory cap, VRAM guard) and the session's log.

use crate::{log::LogView, worker, Shared};
use adw::prelude::*;
use launcher_core::launch::{self, Launch};
use std::{
    rc::Rc,
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
};

pub struct PlayPage {
    pub widget: gtk::Box,
    state: Shared,
    log: LogView,
    banner: adw::Banner,
    session: adw::EntryRow,
    play: gtk::Button,
    stop: gtk::Button,
    status: gtk::Label,
    group: Arc<AtomicU32>,
}

impl PlayPage {
    pub fn new(state: &Shared) -> Rc<Self> {
        let widget = gtk::Box::new(gtk::Orientation::Vertical, 12);
        let banner = adw::Banner::new("");
        widget.append(&banner);

        let content = gtk::Box::new(gtk::Orientation::Vertical, 18);
        content.set_margin_top(18);
        content.set_margin_bottom(18);
        content.set_margin_start(18);
        content.set_margin_end(18);
        content.set_vexpand(true);
        let clamp = adw::Clamp::builder().maximum_size(1100).child(&content).vexpand(true).build();
        widget.append(&clamp);

        let options = adw::PreferencesGroup::builder().title("Session").build();
        let session = adw::EntryRow::builder().title("Session name (empty: from the date and time)").build();
        options.add(&session);
        let config = state.config.borrow().launch.clone();
        let cap = adw::SwitchRow::builder()
            .title("Memory cap")
            .subtitle("Run in a systemd scope, so running out of RAM stops the game, not the desktop")
            .active(config.memory_limit_gib.is_some())
            .build();
        let gib = adw::SpinRow::with_range(4.0, 128.0, 1.0);
        gib.set_title("Cap (GiB)");
        gib.set_value(f64::from(config.memory_limit_gib.unwrap_or(16)));
        gib.set_sensitive(config.memory_limit_gib.is_some());
        let guard = adw::SwitchRow::builder()
            .title("VRAM guard")
            .subtitle("Stop the game before VRAM or GTT runs out, which stalls the whole desktop")
            .active(config.vram_guard)
            .build();
        options.add(&cap);
        options.add(&gib);
        options.add(&guard);
        content.append(&options);

        let buttons = gtk::Box::new(gtk::Orientation::Horizontal, 12);
        let play = gtk::Button::builder().label("Play").css_classes(["suggested-action", "pill"]).build();
        let stop = gtk::Button::builder().label("Stop").css_classes(["destructive-action", "pill"]).sensitive(false).build();
        let status = gtk::Label::builder().xalign(0.0).hexpand(true).css_classes(["dim-label"]).build();
        buttons.append(&play);
        buttons.append(&stop);
        buttons.append(&status);
        content.append(&buttons);

        let log = LogView::new(260);
        content.append(&log.widget);

        let page = Rc::new(Self {
            widget,
            state: state.clone(),
            log,
            banner,
            session,
            play: play.clone(),
            stop: stop.clone(),
            status,
            group: Arc::new(AtomicU32::new(0)),
        });

        {
            let (s, gib) = (state.clone(), gib.clone());
            cap.connect_active_notify(move |row| {
                let on = row.is_active();
                gib.set_sensitive(on);
                let value = gib.value() as u32;
                s.update(|c| c.launch.memory_limit_gib = on.then_some(value));
            });
        }
        {
            let (s, cap) = (state.clone(), cap.clone());
            gib.connect_value_notify(move |row| {
                if cap.is_active() {
                    let value = row.value() as u32;
                    s.update(|c| c.launch.memory_limit_gib = Some(value));
                }
            });
        }
        {
            let s = state.clone();
            guard.connect_active_notify(move |row| {
                let on = row.is_active();
                s.update(|c| c.launch.vram_guard = on);
            });
        }
        {
            let p = page.clone();
            play.connect_clicked(move |_| {
                let name = p.session.text().trim().to_string();
                let name = if name.is_empty() { launch::session_name() } else { name };
                match p.state.config.borrow().launch(name) {
                    Ok(l) => p.run(l, "game"),
                    Err(e) => p.state.toast(&e.to_string()),
                }
            });
        }
        {
            let p = page.clone();
            stop.connect_clicked(move |_| launch::stop(p.group.load(Ordering::Relaxed)));
        }
        {
            let p = page.clone();
            page.widget.connect_map(move |_| p.refresh());
        }
        page
    }

    /// What is missing before a launch, in the banner.
    pub fn refresh(&self) {
        let problems = self.state.config.borrow().launch(String::new()).map(|l| l.problems());
        match problems {
            Ok(p) if p.is_empty() => self.banner.set_revealed(false),
            Ok(p) => {
                self.banner.set_title(&p.join("  ·  "));
                self.banner.set_revealed(true);
            }
            Err(e) => {
                self.banner.set_title(&format!("{e} (Setup page)"));
                self.banner.set_revealed(true);
            }
        }
    }

    /// Runs a launch (the game, or the developer page's warm-up), one at a time.
    pub fn run(self: &Rc<Self>, launch: Launch, what: &'static str) {
        if !self.play.is_sensitive() {
            self.state.toast("A game is already running");
            return;
        }
        let problems = launch.problems();
        if !problems.is_empty() {
            self.refresh();
            self.state.toast(&problems[0]);
            return;
        }
        self.play.set_sensitive(false);
        self.stop.set_sensitive(true);
        self.log.clear();
        self.log.append(&format!("session log: {}\n", launch.log().display()));
        self.status.set_label(&format!("{what} running: {}", launch.session));
        let group = self.group.clone();
        let page = self.clone();
        worker::spawn(
            self.log.clone(),
            move |emit| {
                launch
                    .play_watched(emit, &group)
                    .map(|status| format!("ended: {status}"))
                    .map_err(|e| e.to_string())
            },
            move |result| {
                page.play.set_sensitive(true);
                page.stop.set_sensitive(false);
                let text = match result {
                    Ok(text) => format!("The {what} {text}"),
                    Err(e) => format!("The {what} could not start: {e}"),
                };
                page.status.set_label(&text);
                page.state.toast(&text);
            },
        );
    }
}
