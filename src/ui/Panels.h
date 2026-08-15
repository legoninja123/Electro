#pragma once

#include "app/AppState.h"

namespace electro::ui {

void applyTheme();

void drawNodeEditorPanel(AppState& state);
void drawInspectorPanel(AppState& state);
void drawBoardPanel(AppState& state);
void drawSerialMonitorPanel(AppState& state);
void drawCodePanel(AppState& state);

}  // namespace electro::ui
