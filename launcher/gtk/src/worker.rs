//! Long operations off the UI thread: the job runs on its own thread, its output events reach a log view as they
//! come, and `done` runs on the UI thread with the job's result.

use crate::log::LogView;
use launcher_core::Event;

enum Msg {
    Event(Event),
    Done(Result<String, String>),
}

pub fn spawn<F, D>(log: LogView, job: F, done: D)
where
    F: FnOnce(&mut dyn FnMut(Event)) -> Result<String, String> + Send + 'static,
    D: FnOnce(Result<String, String>) + 'static,
{
    let (tx, rx) = async_channel::unbounded::<Msg>();
    std::thread::spawn(move || {
        let events = tx.clone();
        let result = job(&mut |event| {
            let _ = events.send_blocking(Msg::Event(event));
        });
        let _ = tx.send_blocking(Msg::Done(result));
    });
    gtk::glib::spawn_future_local(async move {
        let mut done = Some(done);
        while let Ok(msg) = rx.recv().await {
            match msg {
                Msg::Event(event) => log.event(&event),
                Msg::Done(result) => {
                    if let Some(done) = done.take() {
                        done(result);
                    }
                    break;
                }
            }
        }
    });
}
