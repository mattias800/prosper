#pragma once

#include "dialog_helpers.hpp"

namespace prosper {

// Runs the window in which the user enters the text a game asks for: an on-screen keyboard for a
// controller or the mouse, and typing on a keyboard. MAIN thread only; returns when the user is done.
// 0 (OK, the text is in the guest's buffer) or 1 (cancelled), as sceImeDialogGetResult reports them.
int run_text_entry_window(const ImeRequest& request);

}   // namespace prosper
