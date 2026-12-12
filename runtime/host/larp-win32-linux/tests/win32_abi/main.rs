#![cfg(target_os = "linux")]

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::{null, null_mut};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Duration;

use larp_pe::ImportSymbol;
use larp_win32_linux::handles::{CloseHandle, WAIT_OBJECT_0, WAIT_TIMEOUT};
use larp_win32_linux::kernel_sync::{
    AcquireSRWLockExclusive, AcquireSRWLockShared, ConditionVariable, CreateEventW, CreateMutexW,
    CreateSemaphoreW, ReleaseMutex, ReleaseSRWLockExclusive, ReleaseSRWLockShared,
    ReleaseSemaphore, SetEvent, SleepConditionVariableSRW, SrwLock, TryAcquireSRWLockExclusive,
    WaitForMultipleObjects, WaitForSingleObject, WakeConditionVariable,
};

fn sym_name(name: &str) -> ImportSymbol {
    ImportSymbol::Name {
        hint: 0,
        name: name.to_owned(),
    }
}

fn resolve_required(dll: &str, name: &str) -> usize {
    let addr = larp_win32_linux::resolve(dll, &sym_name(name))
        .unwrap_or_else(|| panic!("missing symbol {dll}!{name}"));
    assert_ne!(addr, 0, "zero address for {dll}!{name}");
    addr
}

mod audio;
mod crt;
mod kernel;
mod symbols;
mod sync;
