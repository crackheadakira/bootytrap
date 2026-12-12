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
        .title(s.name)
        .subtitle(glib::markup_escape_text(s.description))
        .subtitle_lines(3)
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

pub fn page(state: &Shared) -> gtk::Widget {
    let file = state.config.borrow().settings.clone().or_else(switches::settings_path);
    let saved = file.as_deref().map(switches::saved_values).and_then(Result::ok).unwrap_or_default();
    let ctx = Rc::new(Ctx { state: state.clone(), file: file.clone(), saved: RefCell::new(saved), env: switches::environment_values() });

    let outer = gtk::Box::new(gtk::Orientation::Vertical, 12);
    outer.set_margin_top(18);
    outer.set_margin_bottom(18);
    outer.set_margin_start(18);
    outer.set_margin_end(18);

    let info = gtk::Label::builder()
        .label(format!(
            "{} — changes apply at the next launch; an environment variable wins over the file.",
            file.as_ref().map(|f| f.display().to_string()).unwrap_or_else(|| "no settings file".into())
        ))
        .xalign(0.0)
        .wrap(true)
        .css_classes(["dim-label"])
        .build();
    outer.append(&info);

    let bar = gtk::Box::new(gtk::Orientation::Horizontal, 12);
    let search = gtk::SearchEntry::builder().placeholder_text("Search switches").hexpand(true).build();
    let mut categories: Vec<&str> = SWITCHES.iter().map(|s| s.category).collect();
    categories.sort();
    categories.dedup();
    let mut labels = vec!["All categories"];
    labels.extend(categories.iter().copied());
    let category = gtk::DropDown::from_strings(&labels);
    let advanced = gtk::CheckButton::with_label("Developer switches");
    bar.append(&search);
    bar.append(&category);
    bar.append(&advanced);
    outer.append(&bar);

    let list = gtk::ListBox::builder().selection_mode(gtk::SelectionMode::None).css_classes(["boxed-list"]).build();
    let mut index: Vec<(gtk::ListBoxRow, &'static Switch)> = Vec::new();
    for s in SWITCHES {
        let r = row(&ctx, s);
        list.append(&r);
        index.push((r.upcast(), s));
    }
    let index = Rc::new(index);
    let filter = {
        let (search, category, advanced, index) = (search.clone(), category.clone(), advanced.clone(), index.clone());
        move |row: &gtk::ListBoxRow| {
            let Some((_, s)) = index.iter().find(|(r, _)| r == row) else { return true };
            let chosen = category.selected() as usize;
            if chosen > 0 && categories.get(chosen - 1) != Some(&s.category) {
                return false;
            }
            if chosen == 0 && !advanced.is_active() && ADVANCED.contains(&s.category) {
                return false;
            }
            let q = search.text().to_ascii_lowercase();
            q.is_empty() || s.name.to_ascii_lowercase().contains(&q) || s.description.to_ascii_lowercase().contains(&q)
        }
    };
    list.set_filter_func(filter);
    {
        let list = list.clone();
        search.connect_search_changed(move |_| list.invalidate_filter());
    }
    {
        let list = list.clone();
        category.connect_selected_notify(move |_| list.invalidate_filter());
    }
    {
        let list = list.clone();
        advanced.connect_toggled(move |_| list.invalidate_filter());
    }

    let clamp = adw::Clamp::builder().maximum_size(1100).child(&list).build();
    let scroll = gtk::ScrolledWindow::builder().child(&clamp).vexpand(true).build();
    outer.append(&scroll);
    outer.upcast()
}
