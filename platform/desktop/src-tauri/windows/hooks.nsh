; OAIY's own steps in the Windows installer Tauri builds (tauri.conf.json: bundle > windows > nsis > installerHooks).
;
; An update ends OAIY and starts this installer straight away. A program OAIY ran from its engines folder can still be
; exiting then: the voice server for calls, letting go of two speech models on the GPU, took longer than OAIY waited for
; it, and the installer stopped on "Error opening file for writing ...\resources\engines\oaiy-voice.exe" (Retry then went
; on). OAIY now waits for what it stopped before it starts the installer (update::install in the desktop); this is the same
; wait on the installer's side, for an older OAIY doing the updating and for whatever outlived that wait.
;
; Before any file is written, each file in $INSTDIR\resources\engines is opened for writing, as the installer is about to
; write it; one that cannot be is tried again every half second, 30 seconds in all at most. Only during an update (/UPDATE,
; which the updater passes) is there a wait: run by hand while OAIY is open, the installer asks to close OAIY right after
; this hook, and waiting here first would only put that question off.
;
; A program that is still in use then is moved aside. It may be somebody else's: a server started from OAIY's own folder
; ($INSTDIR\oaiy-server.exe, for an app under development, say) goes on for days, and the install stopped on "Error opening
; file for writing ...\oaiy-server.exe" with half of the new files written. Windows does not let a running program's file be
; written, but it does let it be renamed: it becomes oaiy-server.exe.in-use-1 and goes on running as it was, and a copy of
; it takes its name, for the installer to write over (a copy, so that an install that is called off after this hook leaves
; the program where it was). A file moved aside is deleted by the first install, update or removal that finds it free.
; Should the move fail too, the installer asks as before (Abort, Retry, Ignore).
;
; Nothing is ended here. scripts/check-installer-hooks.mjs tries all of this with programs that are running.

!include LogicLib.nsh

; Half-second steps: 60 is 30 seconds.
!ifndef OAIY_ENGINES_WAIT_STEPS
  !define OAIY_ENGINES_WAIT_STEPS 60
!endif

; Rename FILE, which is in use, to FILE.in-use-1 (to -9: the first name that is free) and put a copy of it in its place.
!macro OAIY_MOVE_ASIDE FILE
  Push "${FILE}" ; before any register is used: FILE may name one
  Exch $5 ; the file
  Push $6 ; the number, then whether it was copied
  Push $7 ; the name it gets
  StrCpy $6 1
  ${Do}
    StrCpy $7 "$5.in-use-$6"
    ${IfNotThen} ${FileExists} "$7" ${|} ${ExitDo} ${|}
    IntOp $6 $6 + 1
  ${LoopUntil} $6 > 9
  ${If} $6 <= 9
    ClearErrors
    Rename "$5" "$7"
    ${If} ${Errors}
      DetailPrint "$5 is still in use: installing all the same"
    ${Else}
      System::Call 'kernel32::CopyFileW(w r7, w r5, i 1) i .r6'
      ${If} $6 = 0
        Rename "$7" "$5"
        DetailPrint "$5 is still in use: installing all the same"
      ${Else}
        DetailPrint "$5 is in use: the old one was moved aside and goes on running"
      ${EndIf}
    ${EndIf}
  ${EndIf}
  ClearErrors
  Pop $7
  Pop $6
  Pop $5
!macroend

; The same for a file that nothing is waited for: only if it is there and cannot be opened for writing.
!macro OAIY_MOVE_ASIDE_IF_IN_USE FILE
  Push $2 ; the file, opened
  ${If} ${FileExists} "${FILE}"
    ClearErrors
    FileOpen $2 "${FILE}" a
    ${If} ${Errors}
      !insertmacro OAIY_MOVE_ASIDE "${FILE}"
    ${Else}
      FileClose $2
    ${EndIf}
  ${EndIf}
  ClearErrors
  Pop $2
!macroend

; Delete what was moved aside and has ended since. What is still running stays: Windows does not let it be deleted.
!macro OAIY_DELETE_MOVED_ASIDE
  Delete "$INSTDIR\oaiy-server.exe.in-use-?"
  Delete "$INSTDIR\resources\engines\*.in-use-?"
  ClearErrors
!macroend

; Wait until every file in DIR can be opened for writing, or STEPS half-seconds have passed in all (one wait for them all,
; not one each), and move aside what is in use even then. A folder that is not there is nothing to wait for.
!macro OAIY_AWAIT_WRITABLE DIR STEPS
  Push $0 ; the search
  Push $1 ; a file's name
  Push $2 ; the file, opened
  Push $3 ; half-seconds waited, for all the files
  Push $4 ; this file was said to be waited for
  StrCpy $3 0
  ClearErrors
  FindFirst $0 $1 "${DIR}\*.*"
  ${DoUntil} $1 == ""
    StrCpy $4 $1 8 -9 ; ".in-use-" of a file moved aside before, whose program still runs: in nobody's way
    ${If} $1 != "."
    ${AndIf} $1 != ".."
    ${AndIf} $4 != ".in-use-"
    ${AndIfNot} ${FileExists} "${DIR}\$1\*.*"
      StrCpy $4 0
      ${Do}
        ClearErrors
        FileOpen $2 "${DIR}\$1" a
        ${IfNot} ${Errors}
          FileClose $2
          ${If} $4 = 1
            DetailPrint "$1 has closed"
          ${EndIf}
          ${ExitDo}
        ${EndIf}
        ${If} $3 >= ${STEPS}
          !insertmacro OAIY_MOVE_ASIDE "${DIR}\$1"
          ${ExitDo}
        ${EndIf}
        ${If} $4 = 0
          DetailPrint "Waiting for $1 to close..."
          StrCpy $4 1
        ${EndIf}
        Sleep 500
        IntOp $3 $3 + 1
      ${Loop}
    ${EndIf}
    ClearErrors
    FindNext $0 $1
  ${Loop}
  ${If} $0 != ""
    FindClose $0
  ${EndIf}
  Pop $4
  Pop $3
  Pop $2
  Pop $1
  Pop $0
!macroend

!macro NSIS_HOOK_PREINSTALL
  !insertmacro OAIY_DELETE_MOVED_ASIDE
  ${If} $UpdateMode = 1
    !insertmacro OAIY_AWAIT_WRITABLE "$INSTDIR\resources\engines" ${OAIY_ENGINES_WAIT_STEPS}
  ${Else}
    !insertmacro OAIY_AWAIT_WRITABLE "$INSTDIR\resources\engines" 0
  ${EndIf}
  ; OAIY Desktop never runs this one itself, so there is no end of it to wait for.
  !insertmacro OAIY_MOVE_ASIDE_IF_IN_USE "$INSTDIR\oaiy-server.exe"
!macroend

; Run by hand over an open OAIY, the hook above moved aside what OAIY itself was running: it has been closed since.
!macro NSIS_HOOK_POSTINSTALL
  !insertmacro OAIY_DELETE_MOVED_ASIDE
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  !insertmacro OAIY_DELETE_MOVED_ASIDE
!macroend
