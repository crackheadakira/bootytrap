# Writes generated/build_commit.h: the repository's short commit, with "+" when runtime/ has uncommitted changes, for
# the performance overlay's footer. Run on every build (the bootytrap_build_commit target); the header is rewritten
# only when the text changes, so an unchanged commit rebuilds nothing.
#   cmake -DREPO=<runtime dir> -DOUT=<header> -P build_commit.cmake
find_package(Git QUIET)
set(commit "unknown")
if(GIT_FOUND)
  execute_process(COMMAND ${GIT_EXECUTABLE} -C ${REPO} rev-parse --short=7 HEAD
                  OUTPUT_VARIABLE head OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE failed)
  if(NOT failed AND head)
    set(commit "${head}")
    execute_process(COMMAND ${GIT_EXECUTABLE} -C ${REPO} status --porcelain --untracked-files=no -- .
                    OUTPUT_VARIABLE changes OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(changes)
      string(APPEND commit "+")
    endif()
  endif()
endif()
set(text "#pragma once\n#define BOOTYTRAP_BUILD_COMMIT \"${commit}\"\n")
if(EXISTS ${OUT})
  file(READ ${OUT} old)
endif()
if(NOT old STREQUAL text)
  file(WRITE ${OUT} "${text}")
endif()
