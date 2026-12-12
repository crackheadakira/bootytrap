//! Switches: the runtime's settings file, every switch with its default, the value saved in the file and an
//! environment override shown apart (it wins over the file). Changes are saved at once and apply at the next launch.

use crate::Shared;
use adw::prelude::*;
use gtk::glib;
use launcher_core::switches::{self, Kind, Switch, SWITCHES};
use std::{cell::RefCell, collections::BTreeMap, path::PathBuf, rc::Rc};

/// Categories most players never need: shown with "Developer switches".
const ADVANCED: [&str; 4] = ["capture", "diag", "probe", "internal"];

fn unquote(v: &str) -> String {
    v.strip_prefix('"').and_then(|v| v.strip_suffix('"')).unwrap_or(v).replace("\\\"", "\"").replace("\\\\", "\\")
}

fn flag_on(text: &str) -> bool {
    !matches!(text.to_ascii_lowercase().as_str(), "" | "0" | "false" | "off" | "no")
}

struct Ctx {
    state: Shared,
    file: Option<PathBuf>,
    saved: RefCell<BTreeMap<String, String>>,
    env: BTreeMap<&'static str, String>,
}

impl Ctx {
    fn save(&self, s: &Switch, value: Option<&str>) -> bool {
        let Some(file) = &self.file else {
            self.state.toast("No settings file (BOOTYTRAP_SETTINGS=none)");
            return false;
        };
        match switches::save_value(file, s, value) {
            Ok(()) => {
                let key = s.key();
                match value {
                    Some(v) => self.saved.borrow_mut().insert(key, s.toml_value(v).unwrap_or_default()),
                    None => self.saved.borrow_mut().remove(&key),
                };
                true
            }
            Err(e) => {
                self.state.toast(&e.to_string());
                false
            }
        }
    }
}

fn row(ctx: &Rc<Ctx>, s: &'static Switch) -> adw::ActionRow {
    let row = adw::ActionRow::builder()
        .title(glib::markup_escape_text(s.description))
        .title_lines(0)
        .subtitle(format!("<tt>{}</tt>", s.name))
        .build();
    let saved = ctx.saved.borrow().get(&s.key()).map(|v| unquote(v));
    let tags = gtk::Box::new(gtk::Orientation::Horizontal, 6);
    tags.set_valign(gtk::Align::Center);
    let tag = |text: &str, class: &str| {
        let l = gtk::Label::builder().label(text).css_classes(["caption", class]).build();
        tags.append(&l);
    };
    if let Some(v) = ctx.env.get(s.name) {
        tag(&format!("environment: {v}"), "warning");
    }
    if s.shader_abi() {
        tag("must match the prepared shaders", "accent");
    }
    row.add_suffix(&tags);

    let reset = gtk::Button::builder()
        .icon_name("edit-undo-symbolic")
        .valign(gtk::Align::Center)
        .css_classes(["flat"])
        .tooltip_text(format!("Back to the default ({})", if s.default.is_empty() { "unset" } else { s.default }))
        .visible(saved.is_some())
        .build();

    match s.kind {
        Kind::Flag => {
            let switch = gtk::Switch::builder()
                .valign(gtk::Align::Center)
                .active(flag_on(saved.as_deref().unwrap_or(s.default)))
                .build();
            {
                let (ctx, reset) = (ctx.clone(), reset.clone());
                switch.connect_state_set(move |_, on| {
                    if ctx.save(s, Some(if on { "true" } else { "false" })) {
                        reset.set_visible(true);
                    }
                    glib::Propagation::Proceed
                });
            }
            {
                let (ctx, switch) = (ctx.clone(), switch.clone());
                reset.connect_clicked(move |b| {
                    if ctx.save(s, None) {
                        b.set_visible(false);
                        switch.set_active(flag_on(s.default));
                        // the toggle just saved the default as a value: remove it again
                        ctx.save(s, None);
                    }
                });
            }
            row.add_suffix(&switch);
            row.set_activatable_widget(Some(&switch));
        }
        Kind::Choice => {
            let names: Vec<&str> = s.choices.iter().map(|c| c[0]).collect();
            let default = if s.default.is_empty() { "unset".to_string() } else { s.default.to_string() };
            let mut labels = vec![format!("Default ({default})")];
            labels.extend(names.iter().map(|n| n.to_string()));
            let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
            let dropdown = gtk::DropDown::from_strings(&refs);
            dropdown.set_valign(gtk::Align::Center);
            // a saved alias shows as its choice
            let at = saved.as_deref().and_then(|v| {
                s.choices.iter().position(|c| c.iter().any(|a| a.eq_ignore_ascii_case(v)))
            });
            dropdown.set_selected(at.map_or(0, |i| i as u32 + 1));
            let ctx2 = ctx.clone();
            dropdown.connect_selected_notify(move |d| {
                let i = d.selected() as usize;
                ctx2.save(s, (i > 0).then(|| s.choices[i - 1][0]));
            });
            row.add_suffix(&dropdown);
            // the dropdown's first entry is the reset
            return row;
        }
        _ => {
            let entry = gtk::Entry::builder()
                .valign(gtk::Align::Center)
                .width_chars(16)
                .placeholder_text(if s.default.is_empty() { "unset" } else { s.default })
                .text(saved.clone().unwrap_or_default())
                .build();
            if matches!(s.kind, Kind::U64 | Kind::F64) {
                entry.set_input_purpose(gtk::InputPurpose::Number);
            }
            let apply = {
                let (ctx, reset) = (ctx.clone(), reset.clone());
                move |e: &gtk::Entry| {
                    let text = e.text().trim().to_string();
                    let value = (!text.is_empty()).then_some(text.as_str());
                    if ctx.save(s, value) {
                        reset.set_visible(value.is_some());
                        e.remove_css_class("error");
                    } else {
                        e.add_css_class("error");
                    }
                }
            };
            entry.connect_activate(apply.clone());
            {
                let focus = gtk::EventControllerFocus::new();
                let (entry2, apply) = (entry.clone(), apply);
                focus.connect_leave(move |_| apply(&entry2));
                entry.add_controller(focus);
            }
            {
                let (ctx, entry) = (ctx.clone(), entry.clone());
                reset.connect_clicked(move |b| {
                    if ctx.save(s, None) {
                        b.set_visible(false);
                        entry.set_text("");
                    }
                });
            }
            row.add_suffix(&entry);
        }
    }
    row.add_suffix(&reset);
    row
}

/// Player-facing categories first, then the developer ones; any other after.
const ORDER: [&str; 11] =
    ["present", "input", "platform", "memory", "pipeline", "shaders", "queue", "capture", "diag", "probe", "internal"];

fn title(category: &str) -> String {
    let mut c = category.chars();
    c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
}

pub fn page(state: &Shared) -> gtk::Widget {
    let file = state.config.borrow().settings.clone().or_else(switches::settings_path);
    let saved = file.as_deref().map(switches::saved_values).and_then(Result::ok).unwrap_or_default();
    let ctx = Rc::new(Ctx { state: state.clone(), file, saved: RefCell::new(saved), env: switches::environment_values() });

    let outer = gtk::Box::new(gtk::Orientation::Vertical, 18);
    outer.set_margin_top(18);
    outer.set_margin_bottom(18);
    outer.set_margin_start(24);
    outer.set_margin_end(24);

    let bar = gtk::Box::new(gtk::Orientation::Horizontal, 12);
    let search = gtk::SearchEntry::builder().placeholder_text("Search switches").hexpand(true).build();
    let advanced = gtk::CheckButton::with_label("Developer switches");
    bar.append(&search);
    bar.append(&advanced);

    let mut categories: Vec<&'static str> = SWITCHES.iter().map(|s| s.category).collect();
    categories.sort_by_key(|c| (ORDER.iter().position(|o| o == c).unwrap_or(ORDER.len()), *c));
    categories.dedup();
    let groups = gtk::Box::new(gtk::Orientation::Vertical, 24);
    let mut entries: Vec<(adw::PreferencesGroup, Vec<(adw::ActionRow, &'static Switch)>, bool)> = Vec::new();
    for category in categories {
        let group = adw::PreferencesGroup::builder().title(title(category)).build();
        let mut members: Vec<&'static Switch> = SWITCHES.iter().filter(|s| s.category == category).collect();
        members.sort_by_key(|s| s.name);
        let rows: Vec<_> = members
            .into_iter()
            .map(|s| {
                let r = row(&ctx, s);
                group.add(&r);
                (r, s)
            })
            .collect();
        groups.append(&group);
        entries.push((group, rows, ADVANCED.contains(&category)));
    }
    let entries = Rc::new(entries);
    let filter = {
        let (search, advanced, entries) = (search.clone(), advanced.clone(), entries.clone());
        move || {
            let q = search.text().to_ascii_lowercase();
            for (group, rows, developer) in entries.iter() {
                let mut any = false;
                for (row, s) in rows {
                    let shown = (!*developer || advanced.is_active())
                        && (q.is_empty()
                            || s.name.to_ascii_lowercase().contains(&q)
                            || s.description.to_ascii_lowercase().contains(&q));
                    row.set_visible(shown);
                    any |= shown;
                }
                group.set_visible(any);
            }
        }
    };
    filter();
    {
        let filter = filter.clone();
        search.connect_search_changed(move |_| filter());
    }
    advanced.connect_toggled(move |_| filter());

    let column = gtk::Box::new(gtk::Orientation::Vertical, 18);
    column.append(&bar);
    column.append(&groups);
    outer.append(&column);
    gtk::ScrolledWindow::builder().child(&outer).vexpand(true).hscrollbar_policy(gtk::PolicyType::Never).build().upcast()
}
