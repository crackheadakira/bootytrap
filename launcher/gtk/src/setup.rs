//! Setup: the folders, what the work folder holds, the build stages (runtime, shaders, patched driver) and the
//! system check. One stage runs at a time; each reuses what is valid, and a failed one can be retried alone.

use crate::{log::LogView, worker, Shared};
use adw::prelude::*;
use gtk::{gio, glib};
use launcher_core::{
    build_runtime, build_shaders,
    launch::runtime_binary,
    preflight::{self, Step},
    radv, Config, ShaderProfile,
};
use std::{cell::RefCell, path::PathBuf, rc::Rc};

const PROFILES: [ShaderProfile; 4] = [ShaderProfile::Auto, ShaderProfile::Portable, ShaderProfile::Rdna, ShaderProfile::Raw];

struct Page {
    state: Shared,
    log: LogView,
    runtime: adw::ActionRow,
    shaders: adw::ActionRow,
    driver: adw::ActionRow,
    actions: RefCell<Vec<gtk::Button>>,
    checks: adw::PreferencesGroup,
    check_rows: RefCell<Vec<adw::ActionRow>>,
}

#[derive(Clone, Copy)]
enum Folder {
    Repo,
    Game,
    Work,
    Saves,
    Settings,
}

impl Folder {
    fn get(self, c: &Config) -> Option<PathBuf> {
        match self {
            Self::Repo => Some(c.repo.clone()),
            Self::Game => c.game.clone(),
            Self::Work => c.work.clone(),
            Self::Saves => c.saves.clone(),
            Self::Settings => c.settings.clone(),
        }
    }

    fn set(self, c: &mut Config, path: Option<PathBuf>) {
        match self {
            Self::Repo => {
                if let Some(p) = path {
                    c.repo = p;
                }
            }
            Self::Game => c.game = path,
            Self::Work => c.work = path,
            Self::Saves => c.saves = path,
            Self::Settings => c.settings = path,
        }
    }

    fn unset(self) -> &'static str {
        match self {
            Self::Repo | Self::Game | Self::Work => "Not set",
            Self::Saves => "The runtime's default save folder",
            Self::Settings => "~/.config/bootytrap/settings.toml (the runtime's default)",
        }
    }
}

fn folder_row(page: &Rc<Page>, title: &str, which: Folder, file: bool) -> adw::ActionRow {
    let row = adw::ActionRow::builder().title(title).build();
    let show = {
        let row = row.clone();
        move |c: &Config| {
            row.set_subtitle(&glib::markup_escape_text(
                &which.get(c).map(|p| p.display().to_string()).unwrap_or_else(|| which.unset().into()),
            ))
        }
    };
    show(&page.state.config.borrow());
    let choose = gtk::Button::builder()
        .icon_name("document-open-symbolic")
        .valign(gtk::Align::Center)
        .css_classes(["flat"])
        .tooltip_text("Choose")
        .build();
    {
        let (page, show) = (page.clone(), show.clone());
        let title = title.to_string();
        choose.connect_clicked(move |_| {
            let dialog = gtk::FileDialog::builder().title(&title).modal(true).build();
            let window = page.state.window.clone();
            let (page, show) = (page.clone(), show.clone());
            let picked = move |result: Result<gio::File, glib::Error>| {
                if let Some(path) = result.ok().and_then(|f| f.path()) {
                    page.state.update(|c| which.set(c, Some(path)));
                    show(&page.state.config.borrow());
                    page.refresh();
                }
            };
            if file {
                dialog.open(Some(&window), gio::Cancellable::NONE, picked);
            } else {
                dialog.select_folder(Some(&window), gio::Cancellable::NONE, picked);
            }
        });
    }
    row.add_suffix(&choose);
    if matches!(which, Folder::Saves | Folder::Settings) {
        let clear = gtk::Button::builder()
            .icon_name("edit-clear-symbolic")
            .valign(gtk::Align::Center)
            .css_classes(["flat"])
            .tooltip_text("Use the default")
            .build();
        let page = page.clone();
        clear.connect_clicked(move |_| {
            page.state.update(|c| which.set(c, None));
            show(&page.state.config.borrow());
        });
        row.add_suffix(&clear);
    }
    row
}

fn action(page: &Rc<Page>, label: &str, style: &str, job: impl Fn(&Rc<Page>) + 'static) -> gtk::Button {
    let button = gtk::Button::builder().label(label).valign(gtk::Align::Center).css_classes([style]).build();
    let p = page.clone();
    button.connect_clicked(move |_| job(&p));
    page.actions.borrow_mut().push(button.clone());
    button
}

impl Page {
    fn busy(&self, on: bool) {
        for b in self.actions.borrow().iter() {
            b.set_sensitive(!on);
        }
    }

    /// Runs one stage: its output in the page's log, a toast when it ends, the state rows refreshed.
    fn stage(
        self: &Rc<Self>,
        name: &'static str,
        job: impl FnOnce(&mut dyn FnMut(launcher_core::Event)) -> Result<String, String> + Send + 'static,
    ) {
        self.busy(true);
        self.log.clear();
        let page = self.clone();
        worker::spawn(self.log.clone(), job, move |result| {
            page.busy(false);
            match result {
                Ok(text) => page.state.toast(&format!("{name}: {text}")),
                Err(e) => page.state.toast(&format!("{name} failed: {e}")),
            }
            page.refresh();
        });
    }

    fn refresh(&self) {
        let c = self.state.config.borrow();
        let runtime = runtime_binary(&c.runtime().build_dir);
        self.runtime.set_subtitle(&glib::markup_escape_text(&if runtime.is_file() {
            format!("Built: {}", runtime.display())
        } else {
            "Not built".into()
        }));
        let (shaders, driver) = match &c.work {
            Some(work) => {
                let index = work.join("shaders/spirv/index.json");
                let count = std::fs::read_to_string(&index)
                    .ok()
                    .map(|t| t.matches("\"stage\"").count());
                let shaders = match count {
                    Some(n) if n > 0 => format!("{n} translated shaders"),
                    _ => "Not prepared".into(),
                };
                let driver = match radv::status(&c.repo, work) {
                    Ok(radv::Status::Ready) => format!("Ready (Mesa {})", radv::MESA_VERSION),
                    Ok(radv::Status::Stale(why)) => format!("Out of date: {why}"),
                    Ok(radv::Status::Unrecorded) => "Installed by hand: use it, or prepare a recorded one".into(),
                    Ok(radv::Status::Missing) => "Not prepared".into(),
                    Err(e) => e.to_string(),
                };
                (shaders, driver)
            }
            None => ("Choose a work folder".into(), "Choose a work folder".into()),
        };
        self.shaders.set_subtitle(&glib::markup_escape_text(&shaders));
        self.driver.set_subtitle(&glib::markup_escape_text(&driver));
    }

    fn run_checks(self: &Rc<Self>) {
        let work = self.state.config.borrow().work.clone();
        let page = self.clone();
        glib::spawn_future_local(async move {
            let checks = gio::spawn_blocking(move || {
                preflight::checks(&[Step::Runtime, Step::Shaders, Step::Driver, Step::Play], work.as_deref())
            })
            .await
            .unwrap_or_default();
            for row in page.check_rows.borrow_mut().drain(..) {
                page.checks.remove(&row);
            }
            for c in checks {
                let icon = if c.ok {
                    "emblem-ok-symbolic"
                } else if c.optional {
                    "dialog-warning-symbolic"
                } else {
                    "dialog-error-symbolic"
                };
                let subtitle = if c.ok { c.detail.clone() } else { format!("{} — {}", c.detail, c.fix) };
                let row = adw::ActionRow::builder()
                    .title(format!("{} ({})", c.name, c.step.as_str()))
                    .subtitle(glib::markup_escape_text(&subtitle))
                    .build();
                row.add_prefix(&gtk::Image::from_icon_name(icon));
                page.checks.add(&row);
                page.check_rows.borrow_mut().push(row);
            }
        });
    }
}

pub fn page(state: &Shared) -> gtk::Widget {
    let prefs = adw::PreferencesPage::new();
    let page = Rc::new(Page {
        state: state.clone(),
        log: LogView::new(280),
        runtime: adw::ActionRow::builder().title("Runtime").build(),
        shaders: adw::ActionRow::builder().title("Shaders").build(),
        driver: adw::ActionRow::builder().title("Patched RADV").build(),
        actions: RefCell::new(Vec::new()),
        checks: adw::PreferencesGroup::builder()
            .title("System check")
            .description("The tools each step needs on this machine")
            .build(),
        check_rows: RefCell::new(Vec::new()),
    });

    let folders = adw::PreferencesGroup::builder()
        .title("Folders")
        .description("Saved in the launcher's configuration and reused by every launch")
        .build();
    folders.add(&folder_row(&page, "Source checkout", Folder::Repo, false));
    folders.add(&folder_row(&page, "Game folder", Folder::Game, false));
    folders.add(&folder_row(&page, "Work folder", Folder::Work, false));
    folders.add(&folder_row(&page, "Save folder", Folder::Saves, false));
    folders.add(&folder_row(&page, "Runtime settings file", Folder::Settings, true));
    prefs.add(&folders);

    let build = adw::PreferencesGroup::builder().title("Installation").build();
    let profile = adw::ComboRow::builder()
        .title("Shader profile")
        .model(&gtk::StringList::new(&PROFILES.map(|p| p.as_str())))
        .build();
    profile.set_selected(PROFILES.iter().position(|p| p.as_str() == state.config.borrow().profile.as_str()).unwrap_or(0) as u32);
    {
        let s = state.clone();
        profile.connect_selected_notify(move |row| {
            let p = PROFILES[row.selected() as usize % PROFILES.len()];
            s.update(|c| c.profile = p);
        });
    }
    let jobs = adw::SpinRow::with_range(1.0, 256.0, 1.0);
    jobs.set_title("Build jobs");
    jobs.set_value(state.config.borrow().jobs.get() as f64);
    {
        let s = state.clone();
        jobs.connect_value_notify(move |row| {
            if let Some(n) = std::num::NonZeroUsize::new(row.value() as usize) {
                s.update(|c| c.jobs = n);
            }
        });
    }
    build.add(&profile);
    build.add(&jobs);

    let b = action(&page, "Build", "suggested-action", |p| {
        let job = p.state.config.borrow().runtime();
        p.stage("Runtime", move |emit| build_runtime(&job, emit).map(|_| "built".into()).map_err(|e| e.to_string()));
    });
    page.runtime.add_suffix(&b);
    let b = action(&page, "Prepare", "suggested-action", |p| {
        let job = p.state.config.borrow().shaders();
        match job {
            Ok(job) => p.stage("Shaders", move |emit| {
                build_shaders(&job, emit).map(|_| "ready".into()).map_err(|e| e.to_string())
            }),
            Err(e) => p.state.toast(&e.to_string()),
        }
    });
    page.shaders.add_suffix(&b);
    let b = action(&page, "Use existing", "flat", |p| {
        let c = p.state.config.borrow().clone();
        let Some(work) = c.work.clone() else { return p.state.toast("Choose a work folder first") };
        p.stage("Patched RADV", move |_| radv::adopt(&c.repo, &work).map_err(|e| e.to_string()));
    });
    page.driver.add_suffix(&b);
    let b = action(&page, "Prepare", "suggested-action", |p| {
        let c = p.state.config.borrow().clone();
        let Some(work) = c.work.clone() else { return p.state.toast("Choose a work folder first") };
        p.stage("Patched RADV", move |emit| radv::prepare(&c.repo, &work, c.jobs, emit).map_err(|e| e.to_string()));
    });
    page.driver.add_suffix(&b);
    build.add(&page.runtime);
    build.add(&page.shaders);
    build.add(&page.driver);
    prefs.add(&build);

    let again = gtk::Button::builder().label("Check again").valign(gtk::Align::Center).css_classes(["flat"]).build();
    {
        let p = page.clone();
        again.connect_clicked(move |_| p.run_checks());
    }
    page.checks.set_header_suffix(Some(&again));
    prefs.add(&page.checks);

    let output = adw::PreferencesGroup::builder().title("Output").build();
    output.add(&page.log.widget);
    prefs.add(&output);

    page.refresh();
    page.run_checks();
    {
        let p = page.clone();
        prefs.connect_map(move |_| p.refresh());
    }
    prefs.upcast()
}
