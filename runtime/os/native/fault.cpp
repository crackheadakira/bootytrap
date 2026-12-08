// fault::guarded's recovery point for the native build (os/fault.h). bt_guard_save records the callee-saved registers
// and returns 0; when the guarded code faults, the handler below (first in larp-loader's vectored chain) writes them
// back into the fault's CONTEXT with RAX = 1, so execution resumes as a second return from bt_guard_save.
#include "os/fault.h"

#include <mutex>

namespace rt::os::fault::native {
namespace {

thread_local Guard* t_top = nullptr;

LONG CALLBACK resume_guard(EXCEPTION_POINTERS* info) {
    Guard* g = t_top;
    if (!g || !info || !info->ExceptionRecord || !info->ContextRecord) return EXCEPTION_CONTINUE_SEARCH;
    if (!g->any && info->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    CONTEXT& c = *info->ContextRecord;
    c.Rbx = g->rbx;
    c.Rbp = g->rbp;
    c.Rsp = g->rsp;
    c.R12 = g->r12;
    c.R13 = g->r13;
    c.R14 = g->r14;
    c.R15 = g->r15;
    c.Rip = g->rip;
    c.Rax = 1;
    return EXCEPTION_CONTINUE_EXECUTION;
}

}  // namespace

void push(Guard* guard) {
    static std::once_flag once;
    std::call_once(once, [] { add_handler(&resume_guard, Order::first); });
    guard->outer = t_top;
    t_top = guard;
}

void pop(Guard* guard) { t_top = guard->outer; }

// System V: the guard arrives in rdi. RSP + 8 and [RSP] are the caller's stack pointer and return address after the
// call returns, which is where a resumed fault continues.
__asm__(R"(
    .text
    .globl bt_guard_save
    .type bt_guard_save, @function
bt_guard_save:
    movq %rbx, 0(%rdi)
    movq %rbp, 8(%rdi)
    leaq 8(%rsp), %rax
    movq %rax, 16(%rdi)
    movq %r12, 24(%rdi)
    movq %r13, 32(%rdi)
    movq %r14, 40(%rdi)
    movq %r15, 48(%rdi)
    movq (%rsp), %rax
    movq %rax, 56(%rdi)
    xorl %eax, %eax
    ret
    .size bt_guard_save, .-bt_guard_save
)");

}  // namespace rt::os::fault::native
