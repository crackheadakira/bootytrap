//! The host's event handles for XApu's result event: Windows' (under Wine, Wine's) through windows-sys, natively
//! larp-win32-linux's kernel32, through the lookup the native main hands over (`bt_audio_set_win32`): the title waits on
//! the event itself, so it must be a handle in the same table as its own WaitForSingleObject's.

use std::ffi::c_void;

#[cfg(windows)]
mod imp {
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

    pub fn create_event() -> *mut c_void {
        // SAFETY: plain auto-reset event, no name.
        unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) }
    }
    pub fn set_event(event: *mut c_void) {
        // SAFETY: an event of ours.
        unsafe { SetEvent(event) };
    }
    pub fn close(event: *mut c_void) {
        // SAFETY: an event of ours, closed once.
        unsafe { CloseHandle(event) };
    }
}

#[cfg(not(windows))]
mod imp {
    use std::ffi::{CStr, c_char, c_void};
    use std::sync::atomic::{AtomicPtr, Ordering};

    /// The host's `dll!name` lookup, handed over at start-up (core/main_native.cpp): no link-time tie to the host
    /// crate, so this crate's own tests link without it (and then have no events).
    pub type Lookup = unsafe extern "C" fn(dll: *const c_char, name: *const c_char) -> *const c_void;
    static LOOKUP: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

    pub fn set_lookup(lookup: Lookup) {
        LOOKUP.store(lookup as *mut (), Ordering::Release);
    }

    fn kernel32(name: &CStr) -> *const c_void {
        let lookup = LOOKUP.load(Ordering::Acquire);
        if lookup.is_null() {
            return std::ptr::null();
        }
        // SAFETY: set_lookup stored a Lookup; it takes two NUL-terminated names.
        unsafe { std::mem::transmute::<*mut (), Lookup>(lookup)(c"kernel32.dll".as_ptr(), name.as_ptr()) }
    }

    type CreateEventW = unsafe extern "win64" fn(*const c_void, i32, i32, *const u16) -> *mut c_void;
    type HandleFn = unsafe extern "win64" fn(*mut c_void) -> i32;

    pub fn create_event() -> *mut c_void {
        let f = kernel32(c"CreateEventW");
        if f.is_null() {
            return std::ptr::null_mut();
        }
        // SAFETY: larp's CreateEventW, Win64 convention; an auto-reset event, no name.
        unsafe { std::mem::transmute::<*const c_void, CreateEventW>(f)(std::ptr::null(), 0, 0, std::ptr::null()) }
    }
    fn call(name: &CStr, event: *mut c_void) {
        let f = kernel32(name);
        if !f.is_null() {
            // SAFETY: larp's SetEvent / CloseHandle, Win64 convention, on an event of ours.
            unsafe { std::mem::transmute::<*const c_void, HandleFn>(f)(event) };
        }
    }
    pub fn set_event(event: *mut c_void) {
        call(c"SetEvent", event);
    }
    pub fn close(event: *mut c_void) {
        call(c"CloseHandle", event);
    }
}

/// An auto-reset event the title can wait on; null when none could be made.
pub fn create_event() -> *mut c_void {
    imp::create_event()
}
pub fn set_event(event: *mut c_void) {
    imp::set_event(event)
}
pub fn close(event: *mut c_void) {
    imp::close(event)
}

/// Natively: the host's Win32 lookup (runtime/host's `bt_host_win32`), called once by the native main before the title
/// runs.
#[cfg(not(windows))]
#[unsafe(no_mangle)]
pub extern "C" fn bt_audio_set_win32(lookup: imp::Lookup) {
    imp::set_lookup(lookup);
}
