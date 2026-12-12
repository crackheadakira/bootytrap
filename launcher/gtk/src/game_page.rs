//! Game settings: the title's own settings (the settings file's [game] table), by section. "Game's preset" leaves a
//! member to the game. The runtime writes the game's own changes back into [game], so the page reads the file again
//! each time it is shown. They apply at the next launch.

use crate::Shared;
use adw::prelude::*;
use gtk::glib;
use launcher_core::{
    game::{self, GameField, GameKind},
    switches,
};
use std::{cell::RefCell, collections::BTreeMap, path::PathBuf, rc::Rc};

const SECTIONS: [(&str, &str); 8] = [
    ("graphics", "Graphics"),
    ("advancedGraphics", "Advanced graphics"),
    ("video", "Video"),
    ("profile.display", "Display"),
    ("physics", "Physics"),
    ("ai", "AI"),
    ("audio", "Audio"),
    ("population", "Population"),
];

const PRESET: &str = "Game's preset";

fn unquote(v: &str) -> String {
    v.strip_prefix('"').and_then(|v| v.strip_suffix('"')).unwrap_or(v).to_string()
}

struct Ctx {
    state: Shared,
    file: Option<PathBuf>,
    saved: RefCell<BTreeMap<String, String>>,
}

impl Ctx {
    fn save(&self, f: &GameField, value: Option<&str>) -> bool {
        let Some(file) = &self.file else {
            self.state.toast("No settings file (BOOTYTRAP_SETTINGS=none)");
            return false;
        };
        match game::save_value(file, f, value) {
            Ok(()) => true,
            Err(e) => {
                self.state.toast(&e.to_string());
                false
            }
        }
    }

    fn saved(&self, f: &GameField) -> Option<String> {
        self.saved.borrow().get(&f.key().to_ascii_lowercase()).map(|v| unquote(v))
    }
}

// A dropdown: the game's preset first, then `choices` (shown, saved)
fn choice(ctx: &Rc<Ctx>, f: &'static GameField, choices: Vec<(String, String)>) -> gtk::DropDown {
    let mut labels = vec![PRESET.to_string()];
    labels.extend(choices.iter().map(|(shown, _)| shown.clone()));
    let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
    let dropdown = gtk::DropDown::from_strings(&refs);
    dropdown.set_valign(gtk::Align::Center);
    let current = ctx.saved(f);
    let at = current
        .as_deref()
        .and_then(|v| choices.iter().position(|(_, saved)| saved.eq_ignore_ascii_case(v)))
        .map_or(0, |i| i + 1);
    dropdown.set_selected(at as u32);
    let ctx = ctx.clone();
    dropdown.connect_selected_notify(move |d| {
        let i = d.selected() as usize;
        let value = (i > 0).then(|| choices[i - 1].1.as_str());
        ctx.save(f, value);
    });
    dropdown
}

fn row(ctx: &Rc<Ctx>, f: &'static GameField) -> adw::ActionRow {
    let row = adw::ActionRow::builder()
        .title(glib::markup_escape_text(&f.label()))
        .title_lines(0)
        .subtitle(format!("<tt>{}</tt>", glib::markup_escape_text(f.key())))
        .build();
    if f.unread {
        let tag = gtk::Label::builder().label("no effect").valign(gtk::Align::Center).css_classes(["caption", "dim-label"]).build();
        row.add_suffix(&tag);
    }
    match f.kind {
        GameKind::Bool => {
            let d = choice(ctx, f, vec![("On".into(), "true".into()), ("Off".into(), "false".into())]);
            row.add_suffix(&d);
        }
        GameKind::Enum if !f.values.is_empty() => {
            let d = choice(ctx, f, f.values.iter().map(|(n, _)| (n.to_string(), n.to_string())).collect());
            row.add_suffix(&d);
        }
        _ => {
            let entry = gtk::Entry::builder()
                .valign(gtk::Align::Center)
                .width_chars(12)
                .placeholder_text("game's preset")
                .text(ctx.saved(f).unwrap_or_default())
                .input_purpose(gtk::InputPurpose::Number)
                .build();
            let apply = {
                let ctx = ctx.clone();
                move |e: &gtk::Entry| {
                    let text = e.text().trim().to_string();
                    if ctx.save(f, (!text.is_empty()).then_some(text.as_str())) {
                        e.remove_css_class("error");
                    } else {
                        e.add_css_class("error");
                    }
                }
            };
            entry.connect_activate(apply.clone());
            let focus = gtk::EventControllerFocus::new();
            let e2 = entry.clone();
            focus.connect_leave(move |_| apply(&e2));
            entry.add_controller(focus);
            row.add_suffix(&entry);
        }
    }
    row
}

pub fn page(state: &Shared) -> gtk::Widget {
    let outer = gtk::Box::new(gtk::Orientation::Vertical, 18);
    outer.set_margin_top(18);
    outer.set_margin_bottom(18);
    outer.set_margin_start(24);
    outer.set_margin_end(24);
    let bar = gtk::Box::new(gtk::Orientation::Horizontal, 12);
    let search = gtk::SearchEntry::builder().placeholder_text("Search settings").hexpand(true).build();
    let unread = gtk::CheckButton::with_label("Settings the game never reads");
    bar.append(&search);
    bar.append(&unread);
    outer.append(&bar);
    let groups = gtk::Box::new(gtk::Orientation::Vertical, 24);
    outer.append(&groups);

    type Entries = Vec<(adw::PreferencesGroup, Vec<(adw::ActionRow, &'static GameField)>)>;
    let entries: Rc<RefCell<Entries>> = Rc::new(RefCell::new(Vec::new()));
    let filter = {
        let (search, unread, entries) = (search.clone(), unread.clone(), entries.clone());
        move || {
            let q = search.text().to_ascii_lowercase();
            for (group, rows) in entries.borrow().iter() {
                let mut any = false;
                for (row, f) in rows {
                    let shown = (!f.unread || unread.is_active())
                        && (q.is_empty() || f.key().to_ascii_lowercase().contains(&q) || f.label().to_ascii_lowercase().contains(&q));
                    row.set_visible(shown);
                    any |= shown;
                }
                group.set_visible(any);
            }
        }
    };
    // (Re)built from the file each time the page is shown: the game writes its own changes back into [game]
    let build = {
        let (state, groups, entries, filter) = (state.clone(), groups.clone(), entries.clone(), filter.clone());
        move || {
            while let Some(child) = groups.first_child() {
                groups.remove(&child);
            }
            let file = state.config.borrow().settings.clone().or_else(switches::settings_path);
            let saved = file.as_deref().map(game::saved_values).and_then(Result::ok).unwrap_or_default();
            let ctx = Rc::new(Ctx { state: state.clone(), file, saved: RefCell::new(saved) });
            let mut built = Vec::new();
            for (section, title) in SECTIONS {
                let mut fields: Vec<&'static GameField> = game::fields().filter(|f| f.section() == section).collect();
                if fields.is_empty() {
                    continue;
                }
                fields.sort_by_key(|f| f.label());
                let group = adw::PreferencesGroup::builder().title(title).build();
                let rows = fields
                    .into_iter()
                    .map(|f| {
                        let r = row(&ctx, f);
                        group.add(&r);
                        (r, f)
                    })
                    .collect();
                groups.append(&group);
                built.push((group, rows));
            }
            *entries.borrow_mut() = built;
            filter();
        }
    };
    {
        let filter = filter.clone();
        search.connect_search_changed(move |_| filter());
    }
    unread.connect_toggled(move |_| filter());
    let scroll = gtk::ScrolledWindow::builder().child(&outer).vexpand(true).hscrollbar_policy(gtk::PolicyType::Never).build();
    scroll.connect_map(move |_| build());
    scroll.upcast()
}
