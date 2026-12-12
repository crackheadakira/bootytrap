use super::*;

fn sched_tid_for_handle(h: *mut c_void) -> Option<libc::pid_t> {
    if h as usize == CURRENT_THREAD_HANDLE {
        return Some(0);
    }
    thread_object_for_handle(h).map(|obj| obj.tid.load(Ordering::Acquire) as libc::pid_t)
}

fn mask_to_cpuset(mask: usize) -> libc::cpu_set_t {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for bit in 0..usize::BITS.min(64) {
            if (mask & (1usize << bit)) != 0 {
                libc::CPU_SET(bit as usize, &mut set);
            }
        }
        set
    }
}

fn cpuset_to_mask(set: &libc::cpu_set_t) -> usize {
    let mut mask = 0usize;
    for bit in 0..usize::BITS.min(64) {
        if unsafe { libc::CPU_ISSET(bit as usize, set) } {
            mask |= 1usize << bit;
        }
    }
    mask
}

pub(super) unsafe extern "win64" fn set_thread_affinity_mask(
    thread: *mut c_void,
    affinity_mask: usize,
) -> usize {
    if affinity_mask == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(pid) = sched_tid_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut prev_set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let prev = if unsafe {
        libc::sched_getaffinity(pid, std::mem::size_of::<libc::cpu_set_t>(), &mut prev_set)
    } == 0
    {
        cpuset_to_mask(&prev_set)
    } else {
        1
    };
    let set = mask_to_cpuset(affinity_mask);
    let _ = unsafe { libc::sched_setaffinity(pid, std::mem::size_of::<libc::cpu_set_t>(), &set) };
    if prev == 0 { affinity_mask } else { prev }
}

pub(super) unsafe extern "win64" fn set_thread_group_affinity(
    thread: *mut c_void,
    group_affinity: *const GroupAffinity,
    previous_group_affinity: *mut GroupAffinity,
) -> i32 {
    if group_affinity.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let ga = unsafe { *group_affinity };
    let prev_mask = unsafe { set_thread_affinity_mask(thread, ga.mask) };
    if prev_mask == 0 {
        return 0;
    }
    if !previous_group_affinity.is_null() {
        unsafe {
            *previous_group_affinity = GroupAffinity {
                mask: prev_mask,
                group: 0,
                reserved: [0; 3],
            };
        }
    }
    1
}

pub(super) unsafe extern "win64" fn get_thread_group_affinity(
    thread: *mut c_void,
    group_affinity: *mut GroupAffinity,
) -> i32 {
    if group_affinity.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let Some(pid) = sched_tid_for_handle(thread) else {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    };
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let mask = if unsafe {
        libc::sched_getaffinity(pid, std::mem::size_of::<libc::cpu_set_t>(), &mut set)
    } == 0
    {
        cpuset_to_mask(&set)
    } else {
        let count = online_cpu_count().min(64);
        if count == 64 {
            usize::MAX
        } else {
            (1usize << count) - 1
        }
    };
    unsafe {
        *group_affinity = GroupAffinity {
            mask,
            group: 0,
            reserved: [0; 3],
        };
    }
    1
}

pub(super) unsafe extern "win64" fn get_process_affinity_mask(
    process: *mut c_void,
    process_affinity_mask: *mut usize,
    system_affinity_mask: *mut usize,
) -> i32 {
    if process as usize != CURRENT_PROCESS_HANDLE {
        set_last_error(ERROR_INVALID_HANDLE);
        return 0;
    }
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let proc_mask =
        if unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) }
            == 0
        {
            cpuset_to_mask(&set)
        } else {
            let count = online_cpu_count().min(64);
            if count == 64 {
                usize::MAX
            } else {
                (1usize << count) - 1
            }
        };
    let count = online_cpu_count().min(64);
    let sys_mask = if count == 64 {
        usize::MAX
    } else {
        (1usize << count) - 1
    };
    unsafe {
        if !process_affinity_mask.is_null() {
            *process_affinity_mask = proc_mask;
        }
        if !system_affinity_mask.is_null() {
            *system_affinity_mask = sys_mask;
        }
    }
    1
}
