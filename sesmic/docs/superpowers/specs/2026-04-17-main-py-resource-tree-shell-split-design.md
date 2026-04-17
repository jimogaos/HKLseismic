# Main.py Resource Tree Shell Split Design

## Summary

This design narrows the first maintainability-focused refactor to one concrete slice of `main.py`: resource-tree selection, context-menu actions, and workspace navigation synchronization.

The goal is not to redesign the whole application. The goal is to turn `MainWindow` from the place where tree interaction logic lives into the place where tree interaction is wired together.

After this phase:

- `main.py` remains the Qt composition root.
- resource-tree interaction decisions move behind a dedicated orchestration boundary.
- existing `controllers/resource_tree_controller.py` and `controllers/workspace_navigation_controller.py` keep their focused responsibilities.
- preview loading, seismic computation, import pipelines, and storage behavior stay functionally unchanged.

## Problem Statement

The repository already shows the start of layered extraction:

- focused helpers exist under `domain/`
- navigation and tree helpers exist under `controllers/`
- several `*_layer.py` files already hold isolated responsibilities

But `main.py` still owns too much of the interaction flow around the resource tree:

- deciding what a tree selection means
- deciding which right-click actions should appear
- translating those actions into application behavior
- synchronizing tree selection with workspace navigation state
- mixing UI event wiring with business-level branching

This makes the file hard to read and hard to change safely. A developer who wants to adjust tree behavior must still understand a large amount of unrelated `MainWindow` code.

## Goals

1. Move resource-tree interaction orchestration out of `MainWindow`.
2. Make selection routing, context-menu routing, and navigation sync readable as one bounded unit.
3. Preserve current user-visible behavior as much as possible.
4. Create a stable structure so later refactors can peel off preview orchestration and project/data actions without redoing this work.

## Non-Goals

This phase does not:

- redesign the overall UI architecture into MVP/MVVM
- rewrite data preview or background worker infrastructure
- move pure seismic/wavelet math again
- refactor dialogs internally
- change database schema or storage formats
- clean up all remaining large files in the repo

## Approaches Considered

### Option A: Keep logic in `main.py`, only extract helper methods

This is the lowest-risk option, but it mostly improves line count rather than architecture. The same coupling remains, only split across more helper methods on the same class.

### Option B: Introduce a dedicated resource-tree interaction controller

This is the recommended option.

`MainWindow` keeps ownership of widgets and UI-only actions, but tree interaction decisions move into a single orchestration object that coordinates:

- tree payload interpretation
- route selection
- context-menu action generation
- delegation back to window callbacks

This preserves the current application shape while creating a real seam.

### Option C: Full shell/presenter overhaul

This would eventually produce the cleanest structure, but it is too broad for the current codebase state. It would entangle this refactor with preview state, project lifecycle, dialogs, and worker orchestration, which increases risk sharply.

## Recommended Architecture

### New Boundary

Introduce a new controller-level unit dedicated to resource-tree interaction orchestration. A working name is:

- `controllers/resource_tree_interaction_controller.py`

This unit becomes the policy layer between raw tree events and the rest of the application.

### Responsibilities

`MainWindow`

- own widgets, dialogs, and direct Qt wiring
- pass tree events and supporting callbacks into the interaction controller
- execute UI-only actions such as opening dialogs, showing menus, and forwarding already-decided commands

`resource_tree_controller.py`

- remain responsible for resource-tree model/state concerns
- continue handling tree data shaping and tree-specific state support

`workspace_navigation_controller.py`

- remain responsible for current route and workspace navigation state
- avoid absorbing tree-specific branching logic

`resource_tree_interaction_controller.py`

- decide what a selection or right-click means
- translate payloads into typed interaction outcomes
- centralize the branching now spread through `MainWindow`
- ask the window layer to perform concrete UI actions through narrow callbacks

## Interaction Model

The new interaction controller should expose a small set of entry points, for example:

- `handle_tree_selection(payload, route_state, selection_context)`
- `build_context_menu_plan(payload, selection_context)`
- `sync_route_from_selection(payload, route_state)`

It should return simple decision objects rather than manipulating widgets directly. Examples:

- “show dataset preview for this payload”
- “open well property dialog”
- “delete these selected nodes”
- “route to workspace overview”

This keeps the controller testable without constructing a full Qt window.

## Data Flow

### Selection Flow

1. `MainWindow` receives tree selection change.
2. It gathers the current payload and route context.
3. It calls the interaction controller.
4. The controller returns a decision describing what should happen.
5. `MainWindow` executes that decision by calling existing preview, property, and navigation methods.

### Context Menu Flow

1. `MainWindow` receives right-click on tree item.
2. It gathers the clicked payload and current multi-selection context.
3. It asks the interaction controller for a menu plan.
4. `MainWindow` renders the menu from that plan.
5. The selected action maps back to a controller-issued command or callback token.
6. `MainWindow` executes the resolved command.

### Navigation Sync Flow

1. A tree selection changes the logical focus.
2. The interaction controller determines the intended route target.
3. `workspace_navigation_controller` is updated through a narrow integration point.
4. `MainWindow` refreshes only the UI pieces needed for that route.

## File-Level Design

### New file

- `controllers/resource_tree_interaction_controller.py`

Suggested contents:

- small dataclasses or lightweight command payloads for interaction outcomes
- selection-routing logic
- context-menu planning logic
- route-sync logic
- no direct widget creation

### Existing files to modify

- `main.py`
  Move tree interaction branching out; keep signal wiring and concrete UI execution.

- `controllers/resource_tree_controller.py`
  Only adjust if a current method belongs more naturally on the new interaction boundary.

- `controllers/workspace_navigation_controller.py`
  Keep narrow and route-focused; only add integration points if the new controller needs them.

## Migration Plan

### Phase 1: Stabilize current interaction seams

- identify the exact `MainWindow` methods responsible for:
  - tree selection routing
  - right-click menu creation
  - route synchronization
- document their input and side effects

### Phase 2: Introduce decision objects

- create small interaction result types
- move pure branching logic first
- keep actual UI execution in `MainWindow`

### Phase 3: Move context-menu planning

- centralize enable/disable logic
- centralize node-type-specific action selection
- keep actual `QMenu` construction in `MainWindow`

### Phase 4: Move selection routing

- centralize mapping from payload/node type to action
- reduce `MainWindow` tree-selection handlers to simple dispatch

### Phase 5: Clean integration boundaries

- remove dead helper methods left behind in `MainWindow`
- rename callbacks so their purpose is obvious
- keep only window-shell responsibilities in the class

## Testing Strategy

This refactor should be validated mostly through behavior-preserving checks:

1. Add targeted unit tests for the new interaction controller using plain payload dictionaries and route-state fixtures.
2. Add focused regression tests for key decisions:
   - workspace root selection
   - project/category/dataset selection routing
   - well-node selection behavior
   - right-click action availability for dataset, well, curve, and trajectory nodes
3. Keep one smoke check on `main.py` import/compile integrity.
4. Reuse existing manual smoke flows in the application:
   - selecting project nodes
   - selecting category nodes
   - selecting datasets
   - right-clicking well and dataset nodes
   - switching between workspace and project views

## Risk Management

### Main risk

The biggest risk is moving logic that still has hidden dependencies on `MainWindow` state.

### Mitigation

- move decision logic before moving execution logic
- keep the first iteration callback-based instead of forcing deep object inversion
- preserve existing method names where helpful during transition
- only collapse duplicate branches after tests confirm equivalent behavior

## Success Criteria

This phase is successful when all of the following are true:

1. `MainWindow` no longer contains the primary branching logic for tree selection and context menus.
2. resource-tree interaction behavior has a single orchestration home outside `main.py`.
3. navigation sync logic is explicit rather than spread across tree handlers.
4. behavior remains unchanged in the main tree interaction flows.
5. the next refactor can target preview orchestration without reopening this boundary.

## Follow-On Work

If this phase lands cleanly, the next best refactor target is:

1. dataset preview orchestration and background-load state handling

After that:

2. project/data action entry points

That order preserves the shell split and continues shrinking `main.py` around coherent seams instead of arbitrary chunks.
