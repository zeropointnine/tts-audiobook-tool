"use strict";

/**
 * Navigation panel widget
 *
 * (Navigation panel toggle button handled elsewhere)
 */
class NavigationPanel {

    activeTab = "sections";
    activeSectionIndex = -1;
    sectionItemEls = [];

    /**
     * @param {Object} config - Configuration object
     * @param {Object} config.mainEl -
     * @param {Object} config.onSelected -
     * @param {Object} config.onChanged -
     */
    constructor(config) {

        const err = Util.validateObject(config, ["mainEl", "onSelected", "onChanged"]);
        if (err) {
            throw new Error(err)
        }

        this.mainEl = config.mainEl;

        // Original (mobile) layout elements
        this.addButton = this.mainEl.querySelector("#bookmarksAddButton");
        this.addButtonDescLine = this.mainEl.querySelector("#bookmarksAddDescLine");
        this.addButtonDesc = this.mainEl.querySelector("#bookmarksAddDesc");
        this.addButtonLocation = this.mainEl.querySelector("#bookmarksAddLocation");
        this.sectionsTab = this.mainEl.querySelector("#sectionsTab");
        this.bookmarksTab = this.mainEl.querySelector("#bookmarksTab");
        this.sectionsView = this.mainEl.querySelector("#sectionsView");
        this.bookmarksView = this.mainEl.querySelector("#bookmarksView");
        this.sectionList = this.mainEl.querySelector("#sectionList");
        this.listHolder = this.mainEl.querySelector("#bookmarksList");

        // Alternate (desktop) layout elements. Independent DOM set; rendering
        // helpers below write into every mounted container, so both layouts
        // stay in sync from the single state owner (this class).
        this.desktopEl = this.mainEl.querySelector("#navigationPanelDesktop");
        this.desktopAddButton = this.mainEl.querySelector("#desktopBookmarksAddButton");
        this.desktopAddButtonDesc = this.mainEl.querySelector("#desktopBookmarksAddDesc");
        this.desktopAddButtonLocation = this.mainEl.querySelector("#desktopBookmarksAddLocation");
        this.desktopSectionList = this.mainEl.querySelector("#desktopSectionList");
        this.desktopListHolder = this.mainEl.querySelector("#desktopBookmarksList");
        this.desktopSectionsRegion = this.mainEl.querySelector("#desktopSectionsRegion");
        this.desktopBookmarksRegion = this.mainEl.querySelector("#desktopBookmarksRegion");

        const els = [
            this.addButton,
            this.addButtonDescLine,
            this.addButtonDesc,
            this.addButtonLocation,
            this.sectionsTab,
            this.bookmarksTab,
            this.sectionsView,
            this.bookmarksView,
            this.sectionList,
            this.listHolder,
            this.desktopEl,
            this.desktopAddButton,
            this.desktopAddButtonDesc,
            this.desktopAddButtonLocation,
            this.desktopSectionList,
            this.desktopListHolder,
            this.desktopSectionsRegion,
            this.desktopBookmarksRegion,
        ];
        for (const el of els) {
            if (!el) {
                throw new Error("Missing html element");
            }
        }

        this.onSelected = config.onSelected;
        this.onChanged = config.onChanged;

        this.indices = [];
        this.sections = [];
        this.currentIndex = -1;
        this.desktopSectionItemEls = [];

        this.addButton.addEventListener('click', () => { this._onAddButton() });
        this.desktopAddButton.addEventListener('click', () => { this._onAddButton() });
        // Div-based controls: Enter/Space activation + keyboard-only focus
        // (see Util.wireDivButton). Activation reuses the click handlers.
        Util.wireDivButton(this.addButton, () => this.addButton.click());
        Util.wireDivButton(this.desktopAddButton, () => this.desktopAddButton.click());
        this.sectionsTab.addEventListener('click', () => { this.selectTab("sections"); });
        this.bookmarksTab.addEventListener('click', () => { this.selectTab("bookmarks"); });
        this.mainEl.addEventListener("click", (e) => { e.stopPropagation(); });

        // Layout-mode hook: CSS picks the visible DOM set from this root
        // attribute. Also the programmatic hook for future layout
        // adjustments (see the desktop alternate layout rules in main.css).
        const layoutMql = window.matchMedia("(min-width: 601px)");
        const applyLayoutMode = (mql) => {
            document.documentElement.setAttribute("data-panel-layout", mql.matches ? "desktop" : "mobile");
            this._applyPanelPadding();
            this._updateDesktopRegionSizing();
        };
        layoutMql.addEventListener("change", applyLayoutMode);
        applyLayoutMode(layoutMql);
        // One ResizeObserver on the desktop container replaces a window
        // resize listener: its box changes on viewport resize and on
        // open/close (the display toggle), and observers deliver at most
        // once per frame after layout, so measurement never runs per event.
        // Hidden panels are skipped inside the method (a display:none box
        // measures nothing).
        new ResizeObserver(() => { this._updateDesktopRegionSizing(); }).observe(this.desktopEl);
    }

    /**
     * Should be called when a new file is opened
     */
    init(textSegments, indices = [], sections = []) {
        this.textSegments = textSegments;
        this.sections = Array.isArray(sections) ? sections : [];
        this._updateTabVisibility();
        this._updateDesktopSectionsVisibility();
        this.selectTab(this._shouldShowTabs() ? "sections" : "bookmarks");
        this.initIndices(indices)
        this._updateSectionList();
    }

    initIndices(indices) {
        this.indices = [];
        if (indices) {
            for (const index of indices) {
                this.addIndex(parseInt(index), false);
            }
        }
        this._updateList();
    }

    /**
     * Should be called when the navigation panel is shown
     */
    updateAddButton(index) {

        this.currentIndex = (index >= 0 && index < this.textSegments.length) ? index : -1;

        // Update the Add button in every mounted layout (mobile and desktop)
        const addButtonConfigs = [
            [this.addButton, this.addButtonDesc, this.addButtonLocation],
            [this.desktopAddButton, this.desktopAddButtonDesc, this.desktopAddButtonLocation],
        ].filter(([addButton]) => addButton);

        for (const [addButton, descEl, locationEl] of addButtonConfigs) {
            if (this.currentIndex > -1) {
                addButton.style.display = "block";
                descEl.textContent = this.textSegments[this.currentIndex].text;
                locationEl.textContent = `${index + 1}/${this.textSegments.length}`;
            } else {
                addButton.style.display = "none";
            }
        }
        this._updateDesktopRegionSizing();
    }

    addIndex(index, andUpdate=true) {
        // Bookmark membership is range-only, playability-agnostic: a
        // bookmark whose segment currently lacks audio stays listed (dimmed
        // via navigationItemNoAudio; selecting it scrolls without playing)
        // instead of being silently dropped -- and the next save would lose
        // it outright.
        if (!this.isIndexInRange(index)) {
            return;
        }
        const exists = (this.indices.indexOf(index) > -1);
        if (exists) {
            return;
        }
        this.indices.push(index);
        this.indices.sort((a, b) => a - b);
        if (andUpdate) {
            this._updateList();
        }
    }

    /**
     * Whether `index` addresses an existing text segment, playability
     * aside. Integer-guarded so malformed persisted indexes (eg NaN from a
     * hand-edited store) are rejected instead of crashing lookups.
     * @param {number} index - Segment index
     * @returns {boolean} True if the index is in range
     */
    isIndexInRange(index) {
        return Number.isInteger(index) && index >= 0 && index < this.textSegments.length;
    }

    /**
     * Whether `index` addresses a segment that has audio. Bookmark and
     * section membership/targeting are range-only: a no-audio bookmark or
     * section stays listed (dimmed, scroll-navigable). This separates the
     * playable targets, which seek and play, from the scroll-only ones --
     * see addIndex() and _getSectionTargetIndex().
     * @param {number} index - Segment index
     * @returns {boolean} True if the index is in range and playable
     */
    isValidIndex(index) {
        if (!this.isIndexInRange(index)) {
            return false;
        }
        const segment = this.textSegments[index];
        if (typeof segment.playable === "boolean") {
            return segment.playable;
        }
        const duration = segment["time_end"] - segment["time_start"];
        return duration > 0;
    }

    removeIndex(indexValue) {
        const a = [];
        for (const i of this.indices) {
            if (i != indexValue) {
                a.push(i);
            }
        }
        this.indices = a;
        this._updateList();
    }

    show() {
       this.selectTab(this.activeTab || "sections");
       ShowUtil.show(this.mainEl, "flex");
       this._updateDesktopRegionSizing();
    }

    hide() {
       ShowUtil.hide(this.mainEl);
    }

    get isShowing() {
        return ShowUtil.isShowing(this.mainEl);
    }

    _updateList() {
        // Render into every mounted bookmark list container (mobile and
        // desktop layouts), each with its own item elements.
        const holders = [this.listHolder, this.desktopListHolder].filter(Boolean);
        for (const holder of holders) {
            holder.replaceChildren();
            if (this.indices.length > 0) {
                for (const index of this.indices) {
                    const itemEl = this._makeBookmarkItemEl(index);
                    holder.appendChild(itemEl);
                }
            } else {
                const noneItem = this._makeElement(`<div class="navigationItemNone">No bookmarks added.</div>`)
                holder.appendChild(noneItem);
            }
        }
        this._updateDesktopRegionSizing();
    }

    updateCurrentSection(index) {
        const sectionIndex = this.sections.findIndex(section =>
            index >= section.start_index && index < section.end_index);
        if (sectionIndex === this.activeSectionIndex) {
            return;
        }

        // Both layouts render their own section items; the shared
        // activeSectionIndex addresses the same position in each item list.
        const itemElsLists = [this.sectionItemEls, this.desktopSectionItemEls].filter(Boolean);
        for (const itemEls of itemElsLists) {
            const previousItem = itemEls[this.activeSectionIndex];
            if (previousItem) {
                previousItem.classList.remove("currentSection");
                previousItem.removeAttribute("aria-current");
            }
            const currentItem = itemEls[sectionIndex];
            if (currentItem) {
                currentItem.classList.add("currentSection");
                currentItem.setAttribute("aria-current", "location");
            }
        }
        this.activeSectionIndex = sectionIndex;
    }

    _updateSectionList() {
        this.sectionItemEls = [];
        this.desktopSectionItemEls = [];
        this.activeSectionIndex = -1;

        // Each mounted layout renders its own item elements (they carry their
        // own listeners); the item arrays drive the current-section indicator.
        const layouts = [
            { listHolder: this.sectionList, itemElsKey: "sectionItemEls" },
            { listHolder: this.desktopSectionList, itemElsKey: "desktopSectionItemEls" },
        ].filter((layout) => layout.listHolder);

        for (const layout of layouts) {
            layout.listHolder.replaceChildren();

            if (this.sections.length === 0) {
                const noneItem = this._makeElement(`<div class="navigationItemNone">No sections available.</div>`);
                layout.listHolder.appendChild(noneItem);
                continue;
            }

            for (const [i, section] of this.sections.entries()) {
                const itemEl = this._makeSectionItemEl(section, i);
                this[layout.itemElsKey].push(itemEl);
                layout.listHolder.appendChild(itemEl);
            }
        }
        this._updateDesktopRegionSizing();
    }

    /**
     * The desktop layout only splits the panel into a sections half and a
     * bookmarks half when there is more than one section (the same threshold
     * that shows/hides the mobile tab strip); otherwise the desktop
     * structure collapses and the bookmark list fills the panel exactly like
     * the normal layout.
     */
    _updateDesktopSectionsVisibility() {
        if (!this.desktopEl) {
            return;
        }
        this.desktopEl.classList.toggle("desktopNoSections", !this._shouldShowTabs());
        this._updateDesktopRegionSizing();
    }

    /**
     * Desktop region sizing. One measurement pass classifies the two regions
     * into exactly one of three modes:
     * - fit: the natural heights sum to at most the sidebar height, so both
     *   regions stack from the top at their natural heights;
     * - half: overflow, but one region's natural height is under half the
     *   sidebar, so that region takes only its natural height (its content
     *   fits with no dead space) and the other fills the rest and scrolls;
     * - pin: both regions are at least half the sidebar, so the sections
     *   region keeps its 50% share and the bookmarks region fills the rest.
     * Natural heights are measured with a temporary unpinning class added
     * and removed inside one synchronous task, so no paint ever shows the
     * measurement pass. Skipped while the drawer is hidden (a hidden panel
     * has no measurable geometry; show() recomputes) and in the collapsed
     * no-sections state, where the bookmark list fills the panel as usual.
     */
    _updateDesktopRegionSizing() {
        // mainEl guard: isShowing reads it, and partially stubbed panels
        // (tests) may not carry it.
        if (!this.desktopEl || !this.mainEl || !this.isShowing) {
            return;
        }
        const classes = this.desktopEl.classList;
        if (classes.contains("desktopNoSections")) {
            classes.remove("desktopRegionsFit");
            classes.remove("desktopSectionsSmall");
            classes.remove("desktopBookmarksSmall");
            classes.remove("desktopSectionsScrollable");
            return;
        }
        const sidebarHeight = this.desktopEl.offsetHeight;
        classes.add("desktopMeasureRegions");
        const sectionsHeight = this.desktopSectionsRegion ? this.desktopSectionsRegion.offsetHeight : 0;
        const bookmarksHeight = this.desktopBookmarksRegion ? this.desktopBookmarksRegion.offsetHeight : 0;
        classes.remove("desktopMeasureRegions");
        // Scroll-fade flag for the gradient above the Bookmarks bar (CSS:
        // #desktopBookmarksBar::before). Measured after the measure pass:
        // while desktopMeasureRegions is on, the list is unpinned to its
        // natural height and would always read as not scrolling.
        const sectionsList = this.desktopSectionList;
        classes.toggle("desktopSectionsScrollable",
            !!sectionsList && sectionsList.scrollHeight > sectionsList.clientHeight);
        const fits = sectionsHeight + bookmarksHeight <= sidebarHeight;
        const sectionsSmall = !fits && sectionsHeight < sidebarHeight / 2;
        // Both regions under half the sidebar would sum to less than the
        // sidebar (fit mode), so at most one can be small here.
        const bookmarksSmall = !fits && !sectionsSmall && bookmarksHeight < sidebarHeight / 2;
        classes.toggle("desktopRegionsFit", fits);
        classes.toggle("desktopSectionsSmall", sectionsSmall);
        classes.toggle("desktopBookmarksSmall", bookmarksSmall);
    }

    selectTab(tabName) {
        if (!this._shouldShowTabs()) {
            this.activeTab = "bookmarks";
            this.sectionsView.style.display = "none";
            this.bookmarksView.style.display = "flex";
            this._applyPanelPadding();
            return;
        }

        this.activeTab = (tabName === "bookmarks") ? "bookmarks" : "sections";

        const isSections = this.activeTab === "sections";
        this.sectionsTab.classList.toggle("selected", isSections);
        this.bookmarksTab.classList.toggle("selected", !isSections);
        this.sectionsTab.setAttribute("aria-selected", isSections ? "true" : "false");
        this.bookmarksTab.setAttribute("aria-selected", isSections ? "false" : "true");
        this.sectionsView.style.display = isSections ? "flex" : "none";
        this.bookmarksView.style.display = isSections ? "none" : "flex";
        this._applyPanelPadding();

        // No blur here: the tabs are tabbable and keyboard-activated, so
        // focus stays on the tab the user just selected. Pointer clicks
        // focus natively but show no ring (the CSS rule is :focus-visible).
    }

    _shouldShowTabs() {
        return this.sections.length > 1;
    }

    _updateTabVisibility() {
        const shouldShowTabs = this._shouldShowTabs();
        this.sectionsTab.parentElement.style.display = shouldShowTabs ? "flex" : "none";
        this._applyPanelPadding();
    }

    /**
     * The panel's top padding exists so full-bleed strips can bleed into it:
     * the mobile tab strip and the desktop collapsed state keep the normal
     * 18px inset. The desktop two-region mode zeroes both top and bottom so
     * the flush Sections header sits against the panel top without a negative
     * margin and the sidebar equals the full panel height, putting the 50%
     * split at the true midpoint of both. Layout mode is read from the
     * data-panel-layout root attribute, the same hook the CSS uses, so the
     * value always matches the visible layout. This method manages only the
     * top/bottom values; the panel carries no horizontal padding in either
     * layout (see the base #navigationPanel rule in main.css — the inset
     * lives on the inner elements).
     */
    _applyPanelPadding() {
        const isDesktop = document.documentElement.getAttribute("data-panel-layout") === "desktop";
        const twoRegion = isDesktop && this._shouldShowTabs();
        this.mainEl.style.paddingTop = twoRegion ? "0px" : "18px";
        this.mainEl.style.paddingBottom = twoRegion ? "0px" : "18px";
    }

    _makeBookmarkItemEl(index) {

        // A bookmark whose segment currently lacks audio renders dimmed
        // (navigationItemNoAudio) but stays clickable: selecting it scrolls
        // to the segment without playing (App.onNavigationItemSelected).
        const hasAudio = this.isValidIndex(index);
        const itemClasses = hasAudio
            ? "navigationItem hoverable"
            : "navigationItem hoverable navigationItemNoAudio";

        // Description text
        const text = this.textSegments[index].text;
        const escapedText = Util.escapeHtml(text);

        // The whole item is the control: the target index, keyboard wiring,
        // and interactive attributes live on the item, so the entire row
        // (padding included) activates it. The text is a pure label. The
        // delete button is a nested control: its handlers stop the click
        // and the keydown from reaching the row, so pressing it never
        // navigates.
        const itemEl = this._makeElement(`<div class="${itemClasses}" data-index="${index}" tabindex="9" role="button" title="${escapedText}">`);
        const textEl = this._makeElement(`<div class="navigationItemText">${escapedText}</div>`);
        itemEl.addEventListener("click", this._onItemClick);
        Util.wireDivButton(itemEl, () => itemEl.click());

        // Location text
        const location = (index + 1) + "";
        const locationEl = this._makeElement(`<div class="navigationItemLocation">${location}</div>`)

        // Delete button
        const deleteButtonEl = this._makeElement(`<div class="bookmarksItemDelete chromelessButton" data-index='${index}' tabindex="9" role="button" aria-label="Delete bookmark"><svg><use href="#iconDelete"></use></svg></div>`);
        deleteButtonEl.addEventListener("click", (e) => { this._onItemDeleteButton(e) } );
        Util.wireDivButton(deleteButtonEl, () => deleteButtonEl.click());

        itemEl.appendChild(textEl);
        itemEl.appendChild(locationEl);
        itemEl.appendChild(deleteButtonEl);
        return itemEl;
    }

    _makeSectionItemEl(section, sectionIndex) {
        const targetIndex = this._getSectionTargetIndex(section);
        const hasTarget = targetIndex >= 0;
        const title = section.title || `Section ${sectionIndex + 1}`;
        const escapedTitle = Util.escapeHtml(title);
        // Three states: a playable target seeks and plays as usual; a
        // target whose segment lacks audio stays listed dimmed
        // (navigationItemNoAudio) and clickable -- selecting it scrolls
        // without playing, matching no-audio bookmarks; only a section
        // with nothing in range to navigate to (malformed or wholly
        // out-of-range) stays fully disabled with no hover tint.
        const itemClasses = !hasTarget
            ? "navigationItem navigationItemDisabled"
            : (this.isValidIndex(targetIndex)
                ? "navigationItem hoverable"
                : "navigationItem hoverable navigationItemNoAudio");
        const location = hasTarget ? `${targetIndex + 1}` : "—";
        // The whole item is the control: the target index, keyboard wiring,
        // and interactive attributes live on the item, so the entire row
        // (padding included) activates it. The text is a pure label.
        const itemAttrs = hasTarget
            ? `data-index="${targetIndex}" data-section-index="${sectionIndex}" tabindex="9" role="button" title="${escapedTitle}"`
            : `tabindex="-1" aria-disabled="true" title="${escapedTitle}"`;

        const itemEl = this._makeElement(`<div class="${itemClasses}" ${itemAttrs}>`);
        const textEl = this._makeElement(`<div class="navigationItemText">${escapedTitle}</div>`);
        if (hasTarget) {
            itemEl.addEventListener("click", this._onItemClick);
            Util.wireDivButton(itemEl, () => itemEl.click());
        }

        const locationEl = this._makeElement(`<div class="navigationItemLocation">${location}</div>`);

        itemEl.appendChild(textEl);
        itemEl.appendChild(locationEl);
        return itemEl;
    }

    /**
     * The segment a section item navigates to: the first segment in the
     * section's range that has audio, else the range's first in-range
     * segment (eg its clamped start) so the item stays scroll-navigable
     * when nothing in the range has audio. Returns -1 only when the range
     * is malformed or wholly out of range, leaving nothing to navigate to.
     * @param {object} section - Section with integer start_index/end_index
     * @returns {number} Target segment index, or -1
     */
    _getSectionTargetIndex(section) {
        if (!section || !Number.isInteger(section.start_index) || !Number.isInteger(section.end_index)) {
            return -1;
        }

        const startIndex = Math.max(0, section.start_index);
        const endIndex = Math.min(section.end_index, this.textSegments.length);

        for (let i = startIndex; i < endIndex; i++) {
            if (this.isValidIndex(i)) {
                return i;
            }
        }

        // No playable segment in range: fall back to the first in-range
        // segment so the item can still scroll to the section.
        return this.isIndexInRange(startIndex) ? startIndex : -1;
    }

    _makeElement(htmlString) {
        const temp = document.createElement("div");
        temp.innerHTML = htmlString;
        return temp.firstElementChild;
    }

    _onAddButton() {
        const exists = (this.indices.indexOf(this.currentIndex) > -1);
        if (exists) {
            return;
        }
        this.addIndex(this.currentIndex);
        this.onChanged();
    }

    _onItemClick = (e) => {
        let index = e.currentTarget.dataset.index;
        index = parseInt(index);
        const isSection = e.currentTarget.dataset.sectionIndex !== undefined;
        this.onSelected(index, isSection);
    }

    _onItemDeleteButton(e) {
        // The delete button sits inside the clickable row: stop the click
        // before the row's navigation handler sees it.
        e.stopPropagation();
        const index = e.currentTarget.dataset.index;
        this.removeIndex(index);
        this.onChanged();
    }
}
