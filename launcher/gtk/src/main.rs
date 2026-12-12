//! The GTK launcher: the same operations as the `launcher` CLI (launcher_core), as five pages.
//! Play: start and stop the game, the player's protections, the session log.
//! Setup: folders, build stages (runtime, shaders, patched driver) and the system check.
//! Game settings: the title's own settings ([game] in the settings file), by section.
//! Switches: the runtime's switches, by category, with defaults and environment overrides shown apart.
//! Developer: profilers, RenderDoc, GPU debugging, extra environment, the pipeline warm-up.

mod developer;
mod game_page;
mod log;
mod play;
mod setup;
mod switches_page;
mod worker;

use adw::prelude::*;
use gtk::glib;
use launcher_core::Config;
use std::{cell::RefCell, path::PathBuf, rc::Rc};

pub struct State {
    pub config: RefCell<Config>,
    pub path: PathBuf,
    pub window: adw::ApplicationWindow,
    pub toasts: adw::ToastOverlay,
}

pub type Shared = Rc<State>;

impl State {
    /// Changes the configuration and saves it at once.
    pub fn update(&self, change: impl FnOnce(&mut Config)) {
        change(&mut self.config.borrow_mut());
        if let Err(e) = self.config.borrow().save(&self.path) {
            self.toast(&format!("Could not save {}: {e}", self.path.display()));
        }
    }

    pub fn toast(&self, text: &str) {
        self.toasts.add_toast(adw::Toast::new(text));
    }
}

fn build_ui(app: &adw::Application) {
    let path = match Config::default_path() {
        Ok(path) => path,
        Err(e) => {
            eprintln!("bootytrap-launcher: {e}");
            return;
        }
    };
    let config = Config::load(&path).unwrap_or_default();
    let window = adw::ApplicationWindow::builder()
        .application(app)
        .title("Bootytrap")
        .default_width(1040)
        .default_height(780)
        .build();
    let toasts = adw::ToastOverlay::new();
    let state: Shared = Rc::new(State { config: RefCell::new(config), path, window: window.clone(), toasts: toasts.clone() });

    let stack = adw::ViewStack::new();
    let play = play::PlayPage::new(&state);
    stack.add_titled_with_icon(&play.widget, Some("play"), "Play", "media-playback-start-symbolic");
    stack.add_titled_with_icon(&setup::page(&state), Some("setup"), "Setup", "folder-symbolic");
    stack.add_titled_with_icon(&game_page::page(&state), Some("game"), "Game settings", "applications-games-symbolic");
    stack.add_titled_with_icon(&switches_page::page(&state), Some("switches"), "Switches", "preferences-system-symbolic");
    stack.add_titled_with_icon(&developer::page(&state, &play), Some("developer"), "Developer", "applications-engineering-symbolic");

    let switcher = adw::ViewSwitcher::builder().stack(&stack).policy(adw::ViewSwitcherPolicy::Wide).build();
    let header = adw::HeaderBar::builder().title_widget(&switcher).build();
    toasts.set_child(Some(&stack));
    let view = adw::ToolbarView::new();
    view.add_top_bar(&header);
    view.set_content(Some(&toasts));
    window.set_content(Some(&view));
    window.present();
}

fn main() -> glib::ExitCode {
    let app = adw::Application::builder().application_id("org.bootytrap.Launcher").build();
    app.connect_activate(build_ui);
    app.run()
}
