# Writes OUT (build_id.h) with the source tree's commit and whether it has uncommitted changes, only when that
# changes, so an unchanged tree rebuilds nothing. Run at every build by the bootytrap_build_id target.
execute_process(COMMAND git -C "${SRC}" rev-parse --short=12 HEAD OUTPUT_VARIABLE commit
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE failed)
if(failed)
  set(commit "unknown")
endif()
execute_process(COMMAND git -C "${SRC}" status --porcelain --untracked-files=no OUTPUT_VARIABLE changes ERROR_QUIET)
if(changes)
  set(commit "${commit}-dirty")
endif()
set(text "#pragma once\n#define BOOTYTRAP_BUILD_ID \"${commit}\"\n")
if(EXISTS "${OUT}")
  file(READ "${OUT}" old)
endif()
if(NOT old STREQUAL text)
  file(WRITE "${OUT}" "${text}")
endif()
