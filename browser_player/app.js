"use strict";

/* global ImageLoader, ImageOverlay, RemoteFileLike */

// Developer toggle: when true, segment-group highlight/hover tints are
// suppressed at init by setting a root attribute the CSS reacts to.
const DISABLE_SEGMENT_GROUP_COLORS = false;

// Generic report for a local-file failure whose code can't name a more
// specific condition.
const LOCAL_FILE_MISSING_MESSAGE = "File missing or renamed";

// Mobile browsers can evict a local audio resource's handle while the tab
// is backgrounded; the element then reports no issues but fails on use.
// Note: the removed ZombieChecker also had a URL-source recovery branch
// (reload src, restore position). Consider restoring that logic if an
// actual need is observed for URL sources.
const AUDIO_HANDLE_EVICTION_MESSAGE =
    "The browser has dropped the handle to the local audio file.\n\n" +
    "This can occur when the mobile browser tab is put into the background while the audio is paused.\n\n" +
    "Please load the file again to resume.";

class App {

    // DOM Elements
    playerHolder;
    audio;
    loadingOverlay;
    currentFileName;

    // Widgets and controllers
    player;
    navigationPanel;
    bookText;
    sleepTimer;
    dragDropController;
    header;
    toast;
    overlayManager;
    menu;
    storageController;
    rootAttributer;
    playerVisibility;
    imageLoader;
    imageOverlay;

    // State variables
    file = null;
    url = null;
    fileId = null;
    metaBookmarkIndices = [];
    isStarted = false;
    isLoading = false;
    loadRequestId = 0;
    // Set when the audio element's error event reports a failure, so the
    // matching play() rejection doesn't stack a second alert on it.
    mediaErrorReported = false;
    // True once the tab has been hidden since the last successful playback;
    // a local-file failure in this state is likely a browser resource
    // eviction rather than a missing or renamed file.
    backgroundedSincePlayback = false;
    pollIntervalId = -1;
    lastStorePositionTime = 0;
    appMetadata = null;
    // Track overlay ownership separately from DOM classes because overlay
    // callbacks can run before OverlayManager finishes hiding its elements.
    scrimOverlayActive = false;
    imageOverlayActive = false;

    constructor() {

        cl("isTouchDevice", Util.isTouchDevice())

        // DOM elements
        this.playerHolder = document.getElementById("playerHolder");
        this.audio = document.getElementById("audio");
        this.loadingOverlay = document.getElementById("loadingOverlay");
        this.currentFileName = document.getElementById("currentFileName");

        // Controllers
        this.storageController = new StorageController();
        this.rootAttributer = new RootAttributer(document.documentElement, this.storageController)

        if (DISABLE_SEGMENT_GROUP_COLORS) {
            document.documentElement.setAttribute("data-segment-group-colors", "off");
        }

        const volume = this.storageController.loadVolume();
        if (volume !== null) {
            this.audio.volume = volume;
        }

        this.sleepTimer = new SleepTimer({
            audio: this.audio,
            rootAttributer: this.rootAttributer,
            sleepTimeLeft: document.getElementById("sleepTimeLeft"),
            onShowToast: (message) => this.toast.show(message),
            onUpdateMenu: () => this.menu.update()
        });
        this.dragDropController = new DragDropController({
            overlay: document.getElementById('dragOverlay'),
            onDropFile: (file) => this.loadAudioFileOrUrl(file, null),
            isLoading: () => this.isLoading
        });

        // Widgets (view controllers for pre-existing DOM elements or groups of elements)
        this.player = new AudioPlayer({
            audioElement: this.audio,
            container: this.playerHolder,
            onPlay: () => this.playerPlay(),
            onSeek: () => this.storePosition(),
        });
        this.imageLoader = new ImageLoader();
        this.imageOverlay = new ImageOverlay({
            overlay: document.getElementById("imageOverlay"),
            img: document.getElementById("imageOverlayImg"),
            previousButton: document.getElementById("imageOverlayPrevious"),
            nextButton: document.getElementById("imageOverlayNext"),
            onShow: () => this.onImageOverlayStart(),
            onHide: () => this.onImageOverlayEnd(),
            onNavigate: (index) => this.bookText.loadImage(index),
        });
        this.navigationPanel = new NavigationPanel({
            mainEl: document.getElementById("navigationPanel"),
            onSelected: (index, isSection) => this.onNavigationItemSelected(index, isSection),
            onChanged: () => this.onBookmarksChanged()
        });
        this.bookText = new BookText({
            textHolder: document.getElementById("outerTextHolder"),
            fileNameLabel: document.getElementById("currentFileName"),
            onSeek: (seconds) => this.onSeek(seconds),
            onPlay: () => this.playerPlay(),
            onStorePosition: (time) => {
                if (!this.audio.paused && this.hasPlaybackPosition()) {
                    this.storePosition(time);
                }
            },
            onAdvancedOnce: () => { this.overlayManager.collapseMenuButton(); },
            onIsPaused: () => this.audio.paused,
            onIsEnded: () => this.audio.ended,
            onPause: () => this.audio.pause(),
            imageLoader: this.imageLoader,
            onImageClick: (src, index) => this.imageOverlay.show(
                src, index, this.bookText.imageHolders.length
            ),
        });
        this.header = new Header({
            mainEl: document.getElementById("loadHolder"),
            helpTemplate: document.getElementById("helpTemplate"),
            onUrlSubmit: (url) => this.loadAudioFileOrUrl(null, url),
            onFileChange: (file) => this.loadAudioFileOrUrl(file, null)
        });
        this.toast = new Toast({
            toast: document.getElementById("toast"),
            onPlay: () => this.playerPlay()
        });
        this.menu = new Menu({
            mainEl: document.getElementById("menuPanel"),
            rootAttributer: this.rootAttributer,
            storageController: this.storageController,
            onScrollTop: () => this.doScrollTop(),
            onHidePanels: () => this.overlayManager.hideAll(),
            onSleepTimerStart: () => this.sleepTimer.start(),
            onSleepTimerClear: () => this.sleepTimer.clear()
        });
        this.overlayManager = new OverlayManager({
            scrim: document.getElementById("scrim"),
            menu: this.menu,
            navigationPanel: this.navigationPanel,
            menuButton: document.getElementById("menuButton"),
            navigationPanelButton: document.getElementById("navigationPanelButton"),
            bookText: this.bookText,
            rootAttributer: this.rootAttributer,
            onOverlayStart: () => this.onOverlayStart(),
            onOverlayEnd: () => this.onOverlayEnd()
        });

        this.playerVisibility = new PlayerVisibilityController({
            playerOverlay: document.getElementById("playerOverlay"),
            playerHolder: this.playerHolder,
            player: this.player
        });

        // Listeners
        this.player.pinBtn.addEventListener("click", this.onPinButtonClick.bind(this));
        this.audio.addEventListener('play', this.onAudioPlay.bind(this));
        this.audio.addEventListener('pause', this.onAudioPause.bind(this));
        this.audio.addEventListener('volumechange', this.onAudioVolumeChange.bind(this));
        this.audio.addEventListener('error', this.onAudioError.bind(this));
        document.addEventListener("keydown", this.onKeyDown.bind(this));
        document.addEventListener('visibilitychange', this.onVisibilityChange.bind(this));

        // Page init
        if (Util.isTouchDevice()) {
            this.player.removePinButton();
        }

        const settings = this.storageController.loadDataAttributes();
        this.menu.applySettings(settings);

        const isPinned = this.storageController.loadPlayerPinned();
        this.player.setPinned(isPinned);

        this.reset();

        // Load audio from queryparam "url" if any
        const urlParams = new URLSearchParams(window.location.search);
        const url = urlParams.get("url");
        if (url) {
            this.loadAudioFileOrUrl(null, url);
        }
    }

    // ========================================

    /**
     * Resets page state to that of being freshly loaded
     */
    reset(dontAddHelp = false, preserveAudio = false) {

        clearInterval(this.pollIntervalId);
        this.pollIntervalId = -1;

        if (!preserveAudio) {
            this.audio.src = "";
            this.audio.load();
        }

        this.isStarted = false;
        this.file = null;
        this.url = "";
        this.fileId = "";
        this.appMetadata = null;
        this.lastStorePositionTime = 0;
        this.backgroundedSincePlayback = false;

        this.rootAttributer.set("data-player-status", "none");
        this.rootAttributer.set("data-book-loaded", null);

        if (document.activeElement && document.activeElement.blur) {
            document.activeElement.blur();
        }

        this.header.clearHelp();
        const lastFileName = this.storageController.loadLastOpened();
        this.header.showLastFileName(lastFileName);
        if (!dontAddHelp) {
            this.header.showHelpIfKeyboard();
        }

        this.header.setHeaderTitle(null);
        this.bookText.clear();
        // The overlay duplicates an object URL ImageLoader is about to revoke.
        this.imageOverlay?.hide();
        // Revokes the previous file's image object URLs
        this.imageLoader.reset();

        this.overlayManager.hideNavigationPanelButton();
    }

    async loadAudioFileOrUrl(pFile, pUrl) {

        // Detect the container by content before any state changes, so every
        // input path (drag-drop, file picker) rejects unsupported files
        // identically, and a rejected file cannot retire the current session.
        // URL sources are detected inside loadAppMetadata, after the source
        // is opened.
        if (pFile) {
            const container = await MetadataUtil.detectContainer(pFile);
            if (!container) {
                alert(MetadataUtil.UNSUPPORTED_FILE_MESSAGE);
                return;
            }
        }

        const requestId = ++this.loadRequestId;
        // Each load owns its alert-suppression flag; a previous load's
        // outcome must not silence this load's alerts.
        this.mediaErrorReported = false;
        this.playerVisibility.hide();

        if (this.toast.isShowingPlayPrompt()) {
            this.toast.hide();
        }

        let preparedAudioSrc = null;
        if (pFile) {
            ShowUtil.hide(this.loadingOverlay);

            // Retire the previous session before the new audio starts, so its poller
            // cannot save the new file's position under the previous file's identity.
            this.reset(true);

            // Request playback while the file-selection/drop gesture is still active.
            // Waiting for metadata parsing first can lose mobile Firefox's autoplay
            // permission, since parsing crosses several asynchronous file reads.
            preparedAudioSrc = URL.createObjectURL(pFile);
            this.audio.src = preparedAudioSrc;
            this.playerPlay(false);
        }

        if (pUrl) {
            // Complete a missing scheme before anything resolves the string
            // against the page URL; both the input box and the ?url= param
            // funnel through here.
            pUrl = AppUtil.completeUrlScheme(pUrl);
            pUrl = AppUtil.transformAudioUrl(pUrl)
            ShowUtil.show(this.loadingOverlay, "flex");
        }

        this.isLoading = true;
        let imageSource = pFile;
        let appMetadata;
        try {
            if (!imageSource && pUrl) {
                imageSource = await MetadataUtil.openUrlSource(pUrl);
            }
            if (requestId === this.loadRequestId) {
                appMetadata = await MetadataUtil.loadAppMetadata(imageSource, pUrl);
            }
        } catch (error) {
            console.error("Error opening audiobook", error);
            appMetadata = MetadataUtil.OPEN_FAILURE_MESSAGE;
        }

        if (requestId !== this.loadRequestId) {
            if (preparedAudioSrc) {
                if (this.audio.src === preparedAudioSrc) {
                    this.audio.pause();
                    this.audio.src = "";
                    this.audio.load();
                }
                URL.revokeObjectURL(preparedAudioSrc);
            }
            return;
        }

        this.isLoading = false;

        if (pUrl) {
            ShowUtil.hide(this.loadingOverlay);
        }

        if (!appMetadata || typeof appMetadata === 'string') {
            if (preparedAudioSrc) {
                this.audio.pause();
                this.audio.src = "";
                this.audio.load();
                URL.revokeObjectURL(preparedAudioSrc);
            }
            const errorMessage = appMetadata || MetadataUtil.NO_ABR_METADATA_MESSAGE;
            // Keep any already-loaded session intact: the failed load never
            // started its own poll loop, and for file loads the early reset()
            // above already retired the previous session.
            if (this.isStarted) {
                // Undo the up-front player hide; the address bar still
                // mirrors the displayed book.
                this.restorePlayerVisibility();
            } else {
                // Match the fresh-load inert state (file loads reset without
                // help), and clear the address bar so a refresh doesn't retry
                // the broken URL.
                this.header.showHelpIfKeyboard();
                this.syncAddressBar(null);
            }
            alert(errorMessage);
            return;
        }

        if (preparedAudioSrc && this.audio.src !== preparedAudioSrc) {
            URL.revokeObjectURL(preparedAudioSrc);
            preparedAudioSrc = null;
        }
        this.start(pFile, pUrl, appMetadata, preparedAudioSrc, imageSource);
    }

    start(file, url, appMetadata, preparedAudioSrc = null, imageSource = null) {
        /**
         * Initialize page with the already-loaded metadata, etc.
         */

        this.reset(true, Boolean(preparedAudioSrc));

        this.file = file;
        this.url = url;
        this.appMetadata = appMetadata;

        this.storageController.setIdentity({
            positionId: appMetadata.identity.positionId,
            bookmarkId: appMetadata.identity.textId,
        });

        const fileName = file ? file.name : url;
        this.storageController.saveLastOpened(fileName);

        this.syncAddressBar(url);

        this.header.hideLastFileName();
        this.rootAttributer.set("data-book-loaded", "true");

        // Init book text (heavy operation)
        const addSectionDividers = (appMetadata.hasBreakAudio === true);
        const textSegments = appMetadata.textSegments;
        const images = appMetadata.images || [];
        if (images.length > 0) {
            const source = imageSource || file || new RemoteFileLike(url);
            const resolveLocations = ({ signal }) => MetadataUtil.resolveAppMetadataImages(source, appMetadata, { signal });
            this.imageLoader.setSource(source, resolveLocations);
        }
        this.bookText.init(
            textSegments,
            addSectionDividers,
            appMetadata.sections || [],
            appMetadata.textSegmentGroups || [],
            images,
        );
        this.bookText.showFileName(fileName)
        // Fall back to the file name when the abr has no explicit title.
        // Trim first so a whitespace-only title also triggers the fallback.
        const explicitTitle = typeof appMetadata.title === "string" ? appMetadata.title.trim() : "";
        this.header.setHeaderTitle(explicitTitle || this.titleFallbackFor(file, url));

        // Init bookmark-related
        this.metaBookmarkIndices = appMetadata.bookmarks || [];
        const shouldMeta = (!this.storageController.hasBookmarks() && this.metaBookmarkIndices.length > 0);
        let indices = null;
        if (shouldMeta) {
            indices = this.metaBookmarkIndices;
            this.storageController.saveBookmarks(indices);
            cl("seeded bookmarks from metadata", indices);
        } else {
            indices = this.storageController.loadBookmarks();
        }
        this.navigationPanel.init(textSegments, indices, appMetadata.sections || []);
        this.overlayManager.showNavigationPanelButton();
        this.bookText.addBookmarkClasses(this.navigationPanel.indices);

        if (Util.isTouchDevice() || this.player.isPinned()) {
            this.playerVisibility.show();
        }

        if (!preparedAudioSrc) {
            this.audio.src = url || URL.createObjectURL(file);
        }
        this.restorePlaybackPosition();
        if (!preparedAudioSrc) {
            this.playerPlay();
        } else if (!this.audio.paused) {
            // Playback may have begun before reset() updated the UI state.
            this.onAudioPlay();
        }

        clearInterval(this.pollIntervalId);
        this.pollIntervalId = setInterval(this.poll.bind(this), 50);

        this.isStarted = true;
    }

    // ========================================
    // Event Handlers
    // ========================================

    onKeyDown(event) {
        const imageOverlayShowing = this.imageOverlay?.isShowing() ?? false;
        // The lightbox owns keyboard focus while open. In particular, Tab
        // must not move focus into the page behind it (including from an
        // input, which would otherwise return early below).
        if (imageOverlayShowing && event.key == "Tab") {
            event.preventDefault();
            document.activeElement?.blur?.();
            return;
        }
        if (imageOverlayShowing && (event.key == "ArrowLeft" || event.key == "ArrowRight")) {
            // The lightbox owns arrow keys while open, including at a boundary
            // where there is no adjacent image and no wraparound.
            event.preventDefault();
            this.imageOverlay.navigate(event.key == "ArrowLeft" ? -1 : 1);
            return;
        }
        if (event.target.tagName == "INPUT") {
            return;
        }

        if (event.key == "Escape") {
            // An open image lightbox takes Escape first: hide it and consume
            // the key (no play/pause fall-through), like an open panel below.
            // The focus-baseline cleanup still runs.
            if (imageOverlayShowing) {
                this.imageOverlay.hide();
            }
            // If the lightbox was open, Escape belongs to it alone. Don't
            // also dismiss a scrim/panel underneath it.
            const scrimWasShowing = !imageOverlayShowing && this.overlayManager.isScrimShowing();
            if (scrimWasShowing) {
                this.overlayManager.hideAll();
            }
            // Escape returns focus to the page baseline ("nowhere") — the
            // keyboard-only route back to working global hotkeys. It covers
            // the four tabbable controls and the player widget's buttons
            // alike: without the latter, Escape on a player button would
            // fall through to the play/pause hotkey below. (For the player,
            // losing focus also retracts the auto-hidden player, unless the
            // mouse is over it.)
            const focused = document.activeElement;
            if (Util.isTabbableControlFocused() || (focused && this.playerHolder.contains(focused))) {
                focused.blur();
                return;
            }
            if (scrimWasShowing || imageOverlayShowing) {
                // Closing an open overlay consumes the key: no play/pause.
                return;
            }
            // Otherwise fall through: Escape toggles playback below when
            // nothing else applies.
        }

        // Hotkeys belong to the page, not to a focused tabbable control:
        // while one of the four controls has focus (keyboard-only state),
        // keys are left to it. Escape above still runs first, so an open
        // panel can always be dismissed.
        if (Util.isTabbableControlFocused()) {
            return;
        }

        const doLoadLocal = function() {
            event.preventDefault();
            this.header.doFileButtonClick()
        }.bind(this);

        if (event.key == "o") {
            // A handled key acts normally, but dismisses the lightbox first.
            this.imageOverlay?.hide();
            doLoadLocal();
            return;
        }

        if (!this.isStarted) {
            return;
        }

        // Handled keys (, . [ ] b) act normally but dismiss the lightbox;
        // unhandled keys leave it open. hide() is a no-op when closed;
        // Escape while the lightbox is open never reaches here (consumed
        // above).
        if ([",", ".", "[", "]", "b"].includes(event.key)) {
            this.imageOverlay?.hide();
        }

        switch (event.key) {
            case "Escape":
                if (this.audio.paused) {
                    this.playerPlay();
                } else {
                    this.audio.pause();
                }
                event.preventDefault();
                break;
            case ",":
                this.bookText.seekAdjacent(this.audio.currentTime, false);
                break;
            case ".":
                this.bookText.seekAdjacent(this.audio.currentTime, true);
                break;
            case "[":
                this.seekTo(this.audio.currentTime - 60);
                break;
            case "]":
                this.seekTo(this.audio.currentTime + 60);
                break;
            case "b":
                this.overlayManager.toggleNavigationPanel();
        }
    }

    onAudioPlay() {
        // Playback succeeded: any earlier background stint can no longer
        // explain a subsequent local-file failure as an eviction.
        this.backgroundedSincePlayback = false;
        if (this.toast.isShowingPlayPrompt()) {
            this.toast.hide();
        }
        this.rootAttributer.set("data-player-status", "play");
        // Re-center on resume even when the highlighted segment hasn't changed.
        // Refresh first so a seek immediately before play uses the new position.
        if (!this.bookText.updateHighlight(this.audio.currentTime)) {
            this.bookText.scrollToIndex(this.bookText.currentIndex);
        }
        this.navigationPanel.updateCurrentSection(this.bookText.getCurrentIndex());
    }

    onAudioPause() {
        this.rootAttributer.set("data-player-status", "pause");
        if (this.hasPlaybackPosition()) {
            this.storePosition();
        }
    }

    onAudioVolumeChange() {
        this.storageController.saveVolume(this.audio.volume);
    }

    onSeek(seconds) {
        let offset = 0.0;
        if (this.audio.paused) {
            // Adjustment is required due to seek limitations w/r/t audio frames
            // (analogous to video seeking limitations w/r/t keyframes).
            // Without offset, when audio is paused, seeked position may not quite reach
            // intended sound segment start time, and so subsequent "next segment" commands
            // will not behave correctly (it would remain "stuck")
            offset = 0.05; // ... is probably a sufficient offset unless audio is encoded with vbr
        }
        this.seekTo(seconds + offset);
    }

    seekTo(seconds) {
        this.audio.currentTime = seconds;
        this.storePosition();
    }

    onAudioError(e) {
        if (!this.file) {
            return;
        }
        const mediaError = e.target.error;
        // The flag rides along in the log: if an evicted element ever fires
        // its play event before erroring, onAudioPlay will have cleared it
        // and the eviction message won't apply. That would show up here as
        // a false flag against a NETWORK code.
        console.error("Local audio file media error", mediaError, { backgroundedSincePlayback: this.backgroundedSincePlayback });
        // An aborted load is an intentional teardown, not a failure state.
        if (!mediaError || mediaError.code === MediaError.MEDIA_ERR_ABORTED) {
            return;
        }
        // Suppress the duplicate play() NotSupportedError alert: the
        // element has already reported this failure.
        this.mediaErrorReported = true;
        this.handleLocalAudioFileUnavailable(this.localAudioMediaErrorMessage(mediaError.code));
    }

    /**
     * Map a local-file MediaError code to its user-facing message. Each
     * message names its condition without asserting a cause the code can't
     * confirm; the raw error is logged at the call site. NETWORK on a local
     * file means the handle died mid-read (moved, renamed, or deleted).
     */
    localAudioMediaErrorMessage(code) {
        switch (code) {
            case MediaError.MEDIA_ERR_NETWORK:
                return "File missing or renamed";
            case MediaError.MEDIA_ERR_DECODE:
                return "File could not be decoded";
            case MediaError.MEDIA_ERR_SRC_NOT_SUPPORTED:
                return "File unreadable or in an unsupported format";
            default:
                return "File could not be read or played";
        }
    }

    onVisibilityChange() {
        if (document.visibilityState === 'hidden') {
            this.backgroundedSincePlayback = true;
        }
    }

    onPinButtonClick() {
        const b = !this.player.isPinned();
        this.player.setPinned(b);
        this.storageController.savePlayerPinned(b);
        if (!b) {
            this.playerVisibility.hide();
        }
    }

    onNavigationItemSelected(index, isSection = false) {
        this.overlayManager.hideAll();
        // A selection whose segment has no audio (eg a bookmark whose audio
        // was never rendered or no longer exists) only scrolls to the
        // segment: there is no timestamp to seek to, and playing from the
        // segment's zero (or gap-clamped) time would misrepresent the
        // selection as playable. Any playback continues untouched -- this is
        // a "show me" gesture, not a pause.
        if (!this.bookText.isPlayableIndex(index)) {
            this.bookText.scrollToIndex(index, isSection === true);
            return;
        }
        // A debounced seek (selections less than 200ms apart) moves nothing,
        // so playing or scrolling would act on the pre-selection position:
        // skip those too.
        const seeked = this.bookText.seekBySegmentIndex(index);
        if (seeked) {
            this.playerPlay();
            // Scroll the text to the selected bookmark immediately. The poll-driven
            // follow-along scroll only fires when the highlighted segment changes
            // (and is animated), so it can't be relied upon here.
            // Sections that open with images scroll to show those too.
            this.bookText.scrollToIndex(index, isSection === true);
        }
    }

    onBookmarksChanged(e) {
        if (this.navigationPanel.indices.length == 0 && this.metaBookmarkIndices.length > 0) {
            if (confirm("Re-add file's embedded bookmarks?")) {
                this.navigationPanel.initIndices(this.metaBookmarkIndices);
            }
        }
        this.storageController.saveBookmarks(this.navigationPanel.indices);
    }

    // ========================================

    poll() {
        this.playerVisibility.updateVisibility();

        if (!this.audio.paused && this.hasPlaybackPosition() && Date.now() - this.lastStorePositionTime > 5000) {
            this.storePosition();
        }

        // Update highlighted text segment
        this.bookText.updateHighlight(this.audio.currentTime);
        this.navigationPanel.updateCurrentSection(this.bookText.getCurrentIndex());
    }

    syncAddressBar(audioFileUrl) {
        const url = new URL(window.location.href);
        url.search = '';
        url.hash = '';

        if (audioFileUrl) {
            url.searchParams.set('url', audioFileUrl);
        }
        window.history.replaceState(null, '', url.toString());
    }

    /**
     * Re-show the player where the visibility controller expects it to be
     * showing (touch/pinned, or mouse already over the player), since its
     * poll-driven updates only react to hover changes.
     */
    restorePlayerVisibility() {
        if (Util.isTouchDevice() || this.player.isPinned() || this.playerVisibility.isInPlayerState()) {
            this.playerVisibility.show();
        }
    }

    doScrollTop() {
        window.scrollTo({ top: 0, left: 0, behavior: 'smooth' });
    }

    /**
     * Derive a title fallback for a loaded file:
     * - local file: its name
     * - URL: the final path segment, or the URL itself if there is none
     * - otherwise: empty string (Header.setHeaderTitle applies its default)
     * @param {File|null} file
     * @param {string|null} url
     * @returns {string}
     */
    titleFallbackFor(file, url) {
        if (file) {
            return file.name || "";
        }
        if (!url) {
            return "";
        }
        try {
            const parsedUrl = new URL(url, window.location.href);
            const segments = parsedUrl.pathname.split("/").filter(Boolean);
            if (segments.length > 0) {
                return decodeURIComponent(segments[segments.length - 1]);
            }
        } catch (_) {
            // Unparseable URL: fall through to using it as-is.
        }
        return url;
    }

    restorePlaybackPosition() {
        let time = this.storageController.loadPosition();
        let message = "exact position restored";
        if (time === null) {
            message = "no position to restore";
            const leafIndex = this.storageController.loadResumeLeaf();
            const segments = this.appMetadata.textSegments;
            if (leafIndex !== null && leafIndex < segments.length) {
                // If audio is missing here, replay earlier text rather than
                // jumping forward past the saved passage.
                for (let i = leafIndex; i >= 0; i--) {
                    if (this.bookText.isPlayableIndex(i)) {
                        time = Math.max(0, segments[i].time_start);
                        message = i === leafIndex
                            ? `inherited leaf ${i}`
                            : `inherited leaf ${leafIndex}; resumed at earlier playable leaf ${i}`;
                        break;
                    }
                }
                if (time === null) {
                    message = `did not inherit leaf ${leafIndex} (no playable leaf at or before it)`;
                }
            }
        }
        if (time !== null) {
            this.audio.currentTime = time;
            // The first follow-along scroll should jump straight to the
            // restored position instead of animating from the top of the
            // document.
            this.bookText.setInstantNextScroll();
        }
        console.log(`[resume] ${message}`);
    }

    hasPlaybackPosition() {
        // Opening/restoring a file isn't listening. In particular, a paused
        // partial export must not overwrite a later shared resume leaf.
        return this.isStarted && !this.audio.ended && !this.audio.seeking && this.audio.played.length > 0;
    }

    storePosition(time = this.audio.currentTime) {
        if (!this.isStarted) {
            return;
        }
        this.storageController.storePosition(time, this.bookText.getSegmentIndexBySeconds(time));
        this.lastStorePositionTime = Date.now();
    }

    async playerPlay(validateLocalFile = true) {
        try {
            if (validateLocalFile) {
                const fileIsReadable = await this.validateLocalFileBeforePlayback();
                if (!fileIsReadable) {
                    return;
                }
            }
            await this.audio.play();
        } catch (error) {
            if (error.name == "NotAllowedError") {
                this.toast.show("Click to play audio", true);
            } else if (error.name == "NotSupportedError") {
                // Diagnostic dump goes to the console; the alert stays
                // human-readable per the player's message style.
                console.error("audio.play() NotSupportedError", error);
                // The element may have already reported this failure via
                // its error event; don't stack a second dialog on it.
                if (!this.mediaErrorReported) {
                    alert("File could not be played: the browser doesn't support its audio format");
                }
                this.storageController.clearLastOpened();
                this.reset();
            } else {
                console.error("audio.play() error - code:", error.code, "name:", error.name, "message:", error.message);
            }
        }
    }

    async validateLocalFileBeforePlayback() {
        if (!this.file) {
            return true;
        }

        try {
            if (this.file.getFile) {
                await this.file.getFile();
            } else if (this.file.slice) {
                await this.file.slice(0, 1).arrayBuffer();
            } else {
                await this.file.arrayBuffer();
            }
            return true;
        } catch (error) {
            console.error("Local audio file validation failed", error);
            this.handleLocalAudioFileUnavailable();
            return false;
        }
    }

    handleLocalAudioFileUnavailable(message = LOCAL_FILE_MISSING_MESSAGE) {
        // "Missing or renamed" is the generic local-file failure report.
        // When the tab has been backgrounded since the last successful
        // playback, browser resource eviction is the likelier cause: say
        // so instead.
        if (message === LOCAL_FILE_MISSING_MESSAGE && this.backgroundedSincePlayback) {
            message = AUDIO_HANDLE_EVICTION_MESSAGE;
        }
        alert(message);
        this.storageController.clearLastOpened();
        this.reset();
    }

    onOverlayStart() {
        this.scrimOverlayActive = true;
        this._syncOverlayState();
    }

    onOverlayEnd() {
        this.scrimOverlayActive = false;
        this._syncOverlayState();
    }

    onImageOverlayStart() {
        this.imageOverlayActive = true;
        // Don't leave keyboard focus on a control behind the lightbox.
        document.activeElement?.blur?.();
        this._syncOverlayState();
    }

    onImageOverlayEnd() {
        this.imageOverlayActive = false;
        this._syncOverlayState();
    }

    _syncOverlayState() {
        const overlayOpen = this.scrimOverlayActive || this.imageOverlayActive;
        if (overlayOpen) {
            document.body.classList.add("bodyNoScroll");
        } else {
            document.body.classList.remove("bodyNoScroll");
        }
        // Match the existing scrim behavior for the main content and custom
        // player while either kind of overlay is open.
        if (overlayOpen) {
            document.getElementById("main").setAttribute("inert", "");
            this.player.makeButtonsInert(true);
        } else {
            document.getElementById("main").removeAttribute("inert");
            this.player.makeButtonsInert(false);
        }
    }
}

function cl(...rest) {
    console.log(...rest);
}
