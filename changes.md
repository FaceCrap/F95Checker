## Changes compared to the current beta/release version(s)

### UI
- Changed the order in which columns are defined and created (this is purely a personal preference so that they appear in the code in the same order as my preferred layout of the list view. Mostly to not have to recreate my preferred layout each time imgui.ini gets reset due to additions of a new column. Any change will now have a minimal impact.) 
- Analogue to the reordering of columns for the list view, the same reordering is applied to the header context menu controlling which columns should be shown.
- Moved the `Installed` and `Finished` checkboxes after the label on the context menu in games views. Tried to make it so these show 'right-aligned' but it needs improving to make them align better with respect to the submenu triangles. And yes, I know they are normally shown on the left, but in true windows menu's there's a column reserved for state indicators and it would go too far to completely redesign the context menu widgets
- Replaced the ambiguous `Last Launched` header context menu icon with a rocket icon since it used the same icon as the `Play` button.
- Shortened some column header labels to reduce extraneous blank space between columns.
- Changed the tab coloring to color the text instead of the tab background to make it a bit less intrusive.
- Slightly reduced the fontsize on the tabs (personal preference, because it allowed all tabs to fit with my screen width)
- Added a column `Status Changed` showing the date the last time a game's status changed (see database section).
- Added a button in the developer column preceeding the developer name. If clicked it will both filter the games to only show games from this developer, and open a webpage with those games displayed in `Last Updates` format.
The same button is also added to the grid cells, replacing the person icon and in the `More Info` popup. 
- Changed the forum score logic to switch between showing the actual forum score and the bayesian average as tooltip to showing the bayesian average and the forum score as tooltip when `Weighted score` is enabled. This does not affect the sorting, just what is displayed when the setting is turned on. Also changed this column to show in a monospaced font. The monospaced font makes the display align neater and switching the visbile value  makes it somewhat less confusing in list view when sorting on this column with the setting turned on.
- Added an option to the context menu of the Refresh button to allow refreshing of only the current tab.
- Added 32pixels to the starting X-position of most tooltips so they don't get partially covered by a larger mouse cursor. 
- Added support for scrolling with RMB plus scrollwheel whenever a horizontal scrollbar is visible.
- Extracted the drawing logic for the counter on the fullscreen preview image viewer to a shared def to also use it for displaying game 'name [id]' and counter on the slideshow. 
- Because I wanted to be able to run both a beta/release version and my version side by side, I use a different `singleton.lock` and titlebar name. Consequently to identify which tray icon belongs to which version I added a tooltip to the tray icon to show the program name.
- Excluded the banners on the 'Updated games' popup from being affected by the `Fit images` setting. So they will always show the full image regardless if the setting is disabled. Banners in the grid/Kanban game cells are not affected and will show the way the setting dictates.
---
### Grid/Kanban view 
- Always show game type overlayed on the banner image similar to F95zone's 'Latest Updates' page.
- Start showing banners from top to bottom instead of from bottom to top so banners immediately start showing in the visible part of the view.
---
### Kanban view only
- Emtpy columns are no longer shown. 
- Column headers show in the color of the label.
---
### More Info popup
- Moved the `Installed` and `Finished` checkboxes after the label.
- Rearranged the order in which fields are shown to a IMO more logical sequence. 
- Completely redesigned the 'normal' timeline view to display entries centered instead of left aligned, adding a horizontal connector line between icon on the left and the corresponding entry.
- Changed the date in 'normal' mode to include the time as here it doesn't affect display width
- Changed the date-time column in compact mode to only show the date and move the time to a tooltip to allow more space for the timeline entry text.
- Start loading/showing previews in the preview strip from left to right instead of in reverse order.
- When the popup is opened, the viewed game is highlighted in the underlying view. This highlight uses the same color as when selecting games, but is not connected to it, so it does not interfere with (multi-)selection. This does mean that when a (multi-)selection is active, the last viewed game may look like it is part of the selection. This is however not the case, so any subsequent bulk operation will not affect the last viewed game. Removal is done in the same way as normal selections (Ctrl-Click).
- Previous/next game navigation now follows column order in Kanban view.
---
### File Picker
- Merged [r37r05p3C7](https://github.com/WillyJL/F95Checker/pulls?q=is%3Apr+state%3Aopen+author%3Ar37r05p3C7)'s PR
- Modified it to allow single-click to open a folder controled by a setting.
### Settings
- Added a setting to the 'Interface' section, to switch between single-/doubleclick to open a folder in the 'FilePicker'.
- Added settings to the `Images` section in the sidebar to activate the slideshow and to control random or sequential showing of game banners for either the current tab or for all games in the database.
- Addded buttons in the 'Style' section of the sidebar to save/load the style to/from 'styles.toml'. The 'load'  button may seem superfluous, since the file is loaded on launch anyway, but if you are changing the colors and don't like the result, having a manual option is faster to revert the changes than restarting the checker.
---
### Slideshow
- Slideshow now makes use of the render method in `imagehelper.py`, so images can get preloaded.
- The black dummy texture no longer sometimes shows between images
- Added prev/next navigation using the left/right arrow keys. Am considering to add the same prev/next navigation buttons as on the fullscreen preview-images viewer but am reluctant to do so.
- Deliberatly limited to only show the main banners ignoring previews. Due to some mentions in the thread requesting to make showing previews conditional for each game instead of globally, I foresaw folks might also have a problem with including the already downloaded previews. The main banner is also more recognizeable and easier associated with a game than its previews.
- Instead of calling `draw_slideshow` at the end of of each view draw method when activated, it is now called from the main loop, disabling drawing the underlying UI. Side effects of this change to the previous version
  - **Popup is opened from the main window**:  
 The slideshow popup is now opened from the main window instead of the `####main_frame` child. 
  - **Game banners unload**:  
When `unload_offscreen_images` is enabled, `post_draw` causes all gid/Kanban view game banners to unload every image not drawn this frame once the slideshow starts, which saves a bit of memory. After ESC they are reloaded, so in grid view and Kanban view game banners pop in briefly, on my system I did not see any noticeable difference in how fast images showed compared to switching from list view to any of the other two views.
  - **recalculate_ids**:  
This variable is only consumed while the games views draw. It stays true during the slideshow and gets handled when the slideshow terminates.
  - **Animated GIFs**:  
This also fixes an hitherto undetected bug, animated GIFs now only animate if `play_gifs` is enabled, since `imagehelper.redraw` only counts for `draw` under that setting. Previously the forced frames animated them regardless. 

### database 
Fields have been added to games, settings and tabs table

| table | field | type | notes |
| :----------------- | :----------------- | :-----------------: | :----------------- |
| games | last_status_change | INTEGER | Added to games list for direct visibility. Same information can be found in the timeline, but that requires opening the `More Info` popup, and scrolling through the timeline to find the latest entry. |
| settings | single_click_folder | INTEGER | single-/doubleclick to open folder in the 'FiePicker'. |
| settings | slideshow_idle_seconds | INTEGER | Currently unused, was previously used for when activation of the slideshow gets controlled by an idle timeout setting besides manual activation. Idle detection may get added again. |
| settings | slideshow_interval | INTEGER | How long to show each image. |
| settings | slideshow_is_playing | INTEGER | Bool to trigger the activation. Also added as trigger to the `draw` bool to suppress drawing the main UI behind the slideshow popup and to only draw frames when the image changes. |
| settings | slideshow_random_order | INTEGER | Controls if the image list contents is shuffled. |
| settings | slideshow_tab_only | INTEGER | Controls if images of only the current tab are shown. |
| settings | slideshow_transition_dur | REAL | Currently unused, was used in GLFW mode to make changing images use a fade transition. Fade transition may also get added again. |
| tabs | pinned_games | TEXT | Currently unused, planned to hold the ID's for pinned games, but is still on the drawing board. |

