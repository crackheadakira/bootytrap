//! Developer: the panel behind `launcher play`'s developer flags, saved in the launcher's configuration, and the
//! pipeline warm-up (run through the Play page, which owns the one running game process).

use crate::{play::PlayPage, Shared};
use adw::prelude::*;
use launcher_core::{
    launch::{self, Developer, Profiler},
    Config,
};
use std::rc::Rc;

const PROFILERS: [Profiler; 3] = [Profiler::None, Profiler::Samply, Profiler::Perf];

fn switch_row(
    state: &Shared,
    group: &adw::PreferencesGroup,
    title: &str,
    subtitle: &str,
    get: fn(&Developer) -> bool,
    set: fn(&mut Developer, bool),
) -> adw::SwitchRow {
    let row = adw::SwitchRow::builder()
        .title(gtk::glib::markup_escape_text(title))
        .subtitle(gtk::glib::markup_escape_text(subtitle))
        .active(get(&state.config.borrow().developer))
        .build();
    let s = state.clone();
    row.connect_active_notify(move |r| {
        let on = r.is_active();
        s.update(|c: &mut Config| set(&mut c.developer, on));
    });
    group.add(&row);
    row
}

pub fn page(state: &Shared, play: &Rc<PlayPage>) -> gtk::Widget {
    let prefs = adw::PreferencesPage::new();
    let d = state.config.borrow().developer.clone();

    let profiling = adw::PreferencesGroup::builder().title("Profiling").build();
    let profiler = adw::ComboRow::builder()
        .title("Profiler")
        .subtitle("Its file lands next to the session log")
        .model(&gtk::StringList::new(&["None", "samply", "perf"]))
        .selected(PROFILERS.iter().position(|p| *p == d.profiler).unwrap_or(0) as u32)
        .build();
    {
        let s = state.clone();
        profiler.connect_selected_notify(move |r| {
            let p = PROFILERS[r.selected() as usize % PROFILERS.len()];
            s.update(|c| c.developer.profiler = p);
        });
    }
    profiling.add(&profiler);
    prefs.add(&profiling);

    let capture = adw::PreferencesGroup::builder().title("RenderDoc").build();
    let rdoc = switch_row(
        state,
        &capture,
        "Capture with RenderDoc",
        "The patched RenderDoc in the work folder; F12 captures into captures/<session>/rdc",
        |d| d.renderdoc,
        |d, v| d.renderdoc = v,
    );
    let memory = adw::SpinRow::with_range(64.0, 8192.0, 64.0);
    memory.set_title("Soft memory limit (MiB)");
    memory.set_subtitle("Each batch of initial states RenderDoc stages");
    memory.set_value(f64::from(d.renderdoc_memory_mib.unwrap_or(256)));
    memory.set_sensitive(d.renderdoc);
    {
        let s = state.clone();
        memory.connect_value_notify(move |r| {
            let v = r.value() as u32;
            s.update(|c| c.developer.renderdoc_memory_mib = Some(v));
        });
    }
    {
        let memory = memory.clone();
        rdoc.connect_active_notify(move |r| memory.set_sensitive(r.is_active()));
    }
    capture.add(&memory);
    prefs.add(&capture);

    let gpu = adw::PreferencesGroup::builder().title("GPU debugging").build();
    let markers = switch_row(
        state,
        &gpu,
        "GPU markers",
        "Breadcrumbs in every list; a device loss leaves a hang package (costs frame time)",
        |d| d.gpu_markers,
        |d, v| d.gpu_markers = v,
    );
    let umr = switch_row(
        state,
        &gpu,
        "umr dump on the first stall",
        "With the markers: the GPU's waves and CP state before the kernel resets the ring",
        |d| d.umr_on_stall,
        |d, v| d.umr_on_stall = v,
    );
    umr.set_sensitive(d.gpu_markers);
    markers.connect_active_notify(move |r| umr.set_sensitive(r.is_active()));
    switch_row(
        state,
        &gpu,
        "RADV hang dumps",
        "RADV_DEBUG=hang: every submission waits, and the shader cache starts over",
        |d| d.radv_hang,
        |d, v| d.radv_hang = v,
    );
    prefs.add(&gpu);

    let run = adw::PreferencesGroup::builder().title("Run").build();
    switch_row(state, &run, "Bind only", "Map and bind, list the imports nobody serves, run nothing", |d| d.bind_only, |d, v| {
        d.bind_only = v
    });
    switch_row(state, &run, "Empty overlay", "Start without the game's earlier file writes", |d| d.clear_overlay, |d, v| {
        d.clear_overlay = v
    });
    switch_row(state, &run, "VRAM guard logs only", "It reports VRAM and GTT but stops nothing", |d| d.guard_log_only, |d, v| {
        d.guard_log_only = v
    });
    let limit = adw::SpinRow::with_range(0.0, 86_400.0, 60.0);
    limit.set_title("Time limit (s)");
    limit.set_subtitle("0: none. At the limit the run ends with SIGABRT, leaving a core");
    limit.set_value(d.time_limit_s.unwrap_or(0) as f64);
    {
        let s = state.clone();
        limit.connect_value_notify(move |r| {
            let v = r.value() as u64;
            s.update(|c| c.developer.time_limit_s = (v > 0).then_some(v));
        });
    }
    run.add(&limit);
    prefs.add(&run);

    let env = adw::PreferencesGroup::builder()
        .title("Environment")
        .description("NAME=VALUE, one per line: wins over the settings file")
        .build();
    let buffer = gtk::TextBuffer::new(None);
    buffer.set_text(&d.environment.join("\n"));
    let view = gtk::TextView::builder().buffer(&buffer).monospace(true).top_margin(6).bottom_margin(6).left_margin(8).build();
    let frame = gtk::ScrolledWindow::builder().child(&view).min_content_height(100).css_classes(["card"]).build();
    {
        let s = state.clone();
        buffer.connect_changed(move |b| {
            let text = b.text(&b.start_iter(), &b.end_iter(), false).to_string();
            let pairs: Vec<String> =
                text.lines().map(str::trim).filter(|l| l.contains('=')).map(String::from).collect();
            s.update(|c| c.developer.environment = pairs);
        });
    }
    env.add(&frame);
    prefs.add(&env);

    let warm = adw::PreferencesGroup::builder()
        .title("Pipeline warm-up")
        .description("Compiles every FSPX compute pipeline into the driver's cache, then ends; same environment as play")
        .build();
    let row = adw::ActionRow::builder().title("FSPX warm-up").build();
    let button = gtk::Button::builder().label("Run").valign(gtk::Align::Center).css_classes(["suggested-action"]).build();
    {
        let (s, play) = (state.clone(), play.clone());
        button.connect_clicked(move |_| {
            let name = launch::session_name().replacen("play", "warm", 1);
            match s.config.borrow().launch(name) {
                Ok(l) => {
                    play.run(l.warm_up(None), "warm-up");
                    s.toast("Warm-up started: its log is on the Play page");
                }
                Err(e) => s.toast(&e.to_string()),
            }
        });
    }
    row.add_suffix(&button);
    warm.add(&row);
    prefs.add(&warm);
    prefs.upcast()
}
