// SPDX-License-Identifier: Apache-2.0
// A local window for the existing chat service. No model code runs in this process.
import AppKit
import IOKit.ps
import WebKit

let jade = NSColor(srgbRed: 0.09, green: 0.295, blue: 0.24, alpha: 1)

func artwork(_ pixels: Int) -> NSBitmapImageRep {
    let image = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: image)
    let scale = NSAffineTransform()
    scale.scale(by: CGFloat(pixels) / 512)
    scale.concat()
    let square = NSBezierPath(roundedRect: NSRect(x: 46, y: 46, width: 420, height: 420),
                              xRadius: 96, yRadius: 96)
    NSGradient(starting: NSColor(srgbRed: 0.2, green: 0.52, blue: 0.41, alpha: 1),
               ending: NSColor(srgbRed: 0.04, green: 0.2, blue: 0.18, alpha: 1))!
        .draw(in: square, angle: -75)
    NSColor(srgbRed: 0.96, green: 0.99, blue: 0.93, alpha: 1).setStroke()
    let ring = NSBezierPath()
    ring.appendArc(withCenter: NSPoint(x: 248, y: 268), radius: 109, startAngle: -21, endAngle: 291)
    ring.lineWidth = 41
    ring.lineCapStyle = .round
    ring.stroke()
    NSColor(srgbRed: 0.71, green: 0.96, blue: 0.66, alpha: 1).setStroke()
    let tail = NSBezierPath()
    tail.move(to: NSPoint(x: 281, y: 225))
    tail.line(to: NSPoint(x: 373, y: 133))
    tail.lineCapStyle = .round
    tail.lineWidth = 41
    tail.stroke()
    NSGraphicsContext.restoreGraphicsState()
    return image
}

// The build helper calls this mode before signing the local bundle.
if CommandLine.arguments.count == 3 && CommandLine.arguments[1] == "--iconset" {
    let dir = URL(fileURLWithPath: CommandLine.arguments[2])
    for size in [16, 32, 128, 256, 512] {
        for scale in [1, 2] {
            let suffix = scale == 2 ? "@2x" : ""
            let url = dir.appendingPathComponent("icon_\(size)x\(size)\(suffix).png")
            try artwork(size * scale).representation(using: .png, properties: [:])!
                .write(to: url, options: .withoutOverwriting)
        }
    }
    exit(0)
}

final class Chat: NSObject, NSApplicationDelegate, NSWindowDelegate, WKNavigationDelegate {
    private var window: NSWindow!
    private var child: Process?
    private var input: Pipe?
    private var web: WKWebView?
    private var origin: URL?
    private var quitting = false
    private var stopReason = "failed"
    private var launchTime = Date()
    private var clock: Timer?
    private var published = false
    private var lowMemory = false
    private var folder: String?
    private var switching = false
    private let folderKey = "C6Folder:" + Bundle.main.bundlePath
    private let choose = NSButton()
    private let label = NSTextField(labelWithString: "")
    private let detail = NSTextField(wrappingLabelWithString: "")
    private let spinner = NSProgressIndicator()
    private let action = NSButton()
    private let status = NSStackView()

    func applicationDidFinishLaunching(_ note: Notification) {
        installMenus()
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1060, height: 720),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.isRestorable = false
        window.delegate = self
        window.title = "Qwen 35B"
        folder = UserDefaults.standard.string(forKey: folderKey)
        updatePower()
        Timer.scheduledTimer(withTimeInterval: 8, repeats: true) { [weak self] _ in
            self?.updatePower()
        }
        window.minSize = NSSize(width: 620, height: 500)
        window.setFrameAutosaveName("Qwen35Window")
        window.center()
        window.appearance = NSAppearance(named: .aqua)
        window.backgroundColor = NSColor(srgbRed: 0.988, green: 0.988, blue: 0.976, alpha: 1)
        let icon = NSImageView(image: NSApp.applicationIconImage)
        icon.imageScaling = .scaleProportionallyUpOrDown
        icon.setFrameSize(NSSize(width: 82, height: 82))
        label.font = .systemFont(ofSize: 26, weight: .semibold)
        label.alignment = .center
        detail.font = .systemFont(ofSize: 15)
        detail.alignment = .center
        detail.textColor = .secondaryLabelColor
        detail.maximumNumberOfLines = 6
        spinner.style = .spinning
        spinner.controlSize = .regular
        action.title = "Try Again"
        action.bezelStyle = .rounded
        action.controlSize = .large
        action.contentTintColor = jade
        action.target = self
        action.action = #selector(start)
        choose.title = "Choose Model Folder…"
        choose.bezelStyle = .rounded
        choose.controlSize = .large
        choose.target = self
        choose.action = #selector(chooseFolder)
        let buttons = NSStackView(views: [action, choose])
        buttons.spacing = 8
        status.orientation = .vertical
        status.alignment = .centerX
        status.spacing = 14
        status.translatesAutoresizingMaskIntoConstraints = false
        for v in [icon, label, detail, spinner, buttons] as [NSView] {
            status.addArrangedSubview(v)
        }
        let content = window.contentView!
        content.addSubview(status)
        NSLayoutConstraint.activate([
            icon.widthAnchor.constraint(equalToConstant: 82),
            icon.heightAnchor.constraint(equalToConstant: 82),
            detail.widthAnchor.constraint(equalToConstant: 456),
            status.centerXAnchor.constraint(equalTo: content.centerXAnchor),
            status.centerYAnchor.constraint(equalTo: content.centerYAnchor, constant: -16)
        ])
        #if !QWEN_TEST
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        #endif
        start()
    }

    func installMenus() {
        let main = NSMenu()
        func menu(_ title: String) -> NSMenu {
            let child = NSMenu(title: title)
            let parent = NSMenuItem()
            main.addItem(parent)
            parent.submenu = child
            return child
        }
        let app = menu("Qwen 35B")
        app.addItem(withTitle: "Hide Qwen 35B", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        app.addItem(withTitle: "Quit Qwen 35B", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let file = menu("File")
        file.addItem(withTitle: "Choose Model Folder…", action: #selector(chooseFolder), keyEquivalent: "o").target = self
        file.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        let edit = menu("Edit")
        for (name, selector, key) in [("Undo","undo:","z"),("Cut","cut:","x"),("Copy","copy:","c"),
                                     ("Paste","paste:","v"),("Select All","selectAll:","a")] {
            edit.addItem(withTitle: name, action: Selector(selector), keyEquivalent: key)
        }
        let view = menu("View")
        view.addItem(withTitle: "Zoom In", action: #selector(bigger), keyEquivalent: "=")
        view.addItem(withTitle: "Zoom Out", action: #selector(smaller), keyEquivalent: "-")
        view.addItem(withTitle: "Actual Size", action: #selector(actual), keyEquivalent: "0")
        NSApp.mainMenu = main
    }

    func updatePower() {
        guard let info = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
              let source = IOPSGetProvidingPowerSourceType(info)?.takeUnretainedValue() else { return }
        window.subtitle = (source as String) == kIOPSBatteryPowerValue
            ? "On battery  ·  Chat can drain your battery quickly"
            : "C6  ·  On this Mac"
    }

    @objc func chooseFolder() {
        guard !quitting, !switching, window.attachedSheet == nil else { return }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = false
        panel.prompt = child == nil ? "Open" : "Restart Chat"
        panel.message = "Choose the C6 folder containing packed.json or its parent."
            + (child == nil ? "" : " Restarting ends this chat and clears its history.")
        panel.beginSheetModal(for: window) { [weak self] response in
            guard let s = self, !s.quitting, response == .OK, let url = panel.url else { return }
            s.folder = url.path
            if s.child == nil { s.start(); return }
            s.switching = true
            s.clock?.invalidate()
            s.web?.isHidden = true
            s.show("Switching models", "Closing the previous session…", waiting: true)
            s.disconnect()
        }
    }

    @objc func bigger() { if let w = web { w.pageZoom = min(1.75, w.pageZoom + 0.125) } }
    @objc func smaller() { if let w = web { w.pageZoom = max(0.75, w.pageZoom - 0.125) } }
    @objc func actual() { web?.pageZoom = 1 }

    func show(_ title: String, _ message: String, waiting: Bool) {
        label.stringValue = title
        detail.stringValue = message
        status.isHidden = false
        action.isHidden = waiting
        choose.isHidden = waiting
        spinner.isHidden = !waiting
        if waiting { spinner.startAnimation(nil) } else { spinner.stopAnimation(nil) }
    }

    func ended(_ reason: String) {
        clock?.invalidate()
        web?.stopLoading()
        web?.removeFromSuperview()
        web = nil
        origin = nil
        let messages: [String:(String, String)] = [
            "idle": ("Session ended", "After 20 minutes without a request, the model releases its memory. Start a new session when you’re ready."),
            "busy": ("A model is already running", "Wait for the current test or chat to finish, then try again. Only one model can run at a time."),
            "memory": ("Session stopped for memory safety", "Memory pressure, swap growth or the process limit stopped this session. Close unused apps if needed and try again."),
            "drive": ("Check your storage", "Check the space on the model drive and your Mac. Keep the drive connected until you quit."),
            "model": ("Choose a C6 model", "Reconnect your drive and try again, or choose a complete C6 folder containing packed.json. You can also select its parent folder."),
            "setup": ("Check the installation", "Keep the source folder and its Python environment in place. If you moved them, rebuild the app from that folder."),
            "port": ("Local connection unavailable", "Try again to request a different local port."),
            "failed": ("Chat couldn’t start", "Check available memory and the model drive. To see a detailed error, try the chat command in Terminal.")
        ]
        let state = messages[reason] ?? messages["failed"]!
        action.title = reason == "idle" ? "Start New Session" : "Try Again"
        show(state.0, state.1, waiting: false)
        #if QWEN_TEST
        print("Stopped \(reason)")
        NSApp.terminate(nil)
        #endif
    }

    @objc func start() {
        guard child == nil, !quitting else { return }
        guard let dir = Bundle.main.resourceURL,
              let data = try? Data(contentsOf: dir.appendingPathComponent("Host.json")),
              let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let python = cfg["python"] as? String,
              python.hasPrefix("/") else { ended("setup"); return }
        let process = Process()
        let control = Pipe()
        let output = Pipe()
        process.executableURL = URL(fileURLWithPath: python)
        process.arguments = ["-IB", dir.appendingPathComponent("app_host.py").path]
        if let folder = folder { process.arguments?.append(folder) }
        process.standardInput = control
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        process.environment = ["PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": NSHomeDirectory(),
            "TMPDIR": NSTemporaryDirectory(), "LANG": "en_US.UTF-8", "PYTHONUTF8": "1"]
        child = process
        stopReason = "failed"
        input = control
        launchTime = Date()
        published = false
        lowMemory = false
        show("Opening Qwen 35B", "Checking the model, storage and available memory…", waiting: true)
        do { try process.run() } catch { child = nil; input = nil; ended("setup"); return }
        clock = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            guard let s = self, !s.published, !s.quitting else { return }
            let elapsed = Int(Date().timeIntervalSince(s.launchTime))
            let tip = s.lowMemory ? "Memory is low. Loading anyway. Replies may be slower." : "Keep your model drive connected."
            s.detail.stringValue = "Loading C6 from disk  ·  \(elapsed) s\n\(tip)"
        }
        // Read only the bridge's status vocabulary. The bridge never forwards
        // requests, responses or raw Terminal output to the window.
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let reader = output.fileHandleForReading
            var buffer = Data()
            while true {
                let part = reader.availableData
                if part.isEmpty { break }
                buffer.append(part)
                while let index = buffer.firstIndex(of: 10) {
                    let line = String(decoding: buffer[..<index], as: UTF8.self)
                    buffer.removeSubrange(...index)
                    DispatchQueue.main.async { self?.receive(line) }
                }
            }
            process.waitUntilExit()
            DispatchQueue.main.async { self?.finished() }
        }
    }

    func receive(_ line: String) {
        if quitting || switching { return }
        if line == "caution" && !published {
            lowMemory = true
            detail.stringValue = "Memory is low. Loading anyway. Replies may be slower."
            return
        }
        let parts = line.split(separator: " ")
        if parts.count == 2, parts[0] == "ready", let port = Int(parts[1]),
           (1024...65535).contains(port), !published,
           let url = URL(string: "http://127.0.0.1:\(port)/") {
            clock?.invalidate()
            published = true
            display(url)
        } else { stopReason = line }
    }

    func display(_ url: URL) {
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        let script = """
        const brand = document.querySelector('.brand')
        if (brand) {
          brand.lastChild.textContent = 'Qwen 35B'
          const old = brand.querySelector('img')
          if (old) old.remove()
        }
        document.title = 'Qwen 35B'
        """
        config.userContentController.addUserScript(WKUserScript(source: script,
                injectionTime: .atDocumentEnd, forMainFrameOnly: true))
        let content = window.contentView!
        let chat = WKWebView(frame: content.bounds, configuration: config)
        chat.autoresizingMask = [.width, .height]
        chat.navigationDelegate = self
        chat.isHidden = true
        content.addSubview(chat)
        web = chat
        origin = url
        chat.load(URLRequest(url: url))
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let origin = origin, action.request.url == origin, action.targetFrame?.isMainFrame == true else {
            decisionHandler(.cancel)
            return
        }
        decisionHandler(.allow)
    }

    func webView(_ w: WKWebView, didFinish navigation: WKNavigation!) {
        guard w === web, !quitting, !switching else { return }
        if let folder = folder { UserDefaults.standard.set(folder, forKey: folderKey) }
        status.isHidden = true
        spinner.stopAnimation(nil)
        w.isHidden = false
        window.makeFirstResponder(w)
        #if QWEN_TEST
        checkPage(w)
        #endif
    }

    func webView(_ w: WKWebView, didFailProvisionalNavigation n: WKNavigation!, withError e: Error) {
        if w === web && !quitting { stopReason = "port"; disconnect() }
    }
    func webView(_ w: WKWebView, didFail n: WKNavigation!, withError e: Error) {
        if w === web && !quitting { stopReason = "port"; disconnect() }
    }
    func webViewWebContentProcessDidTerminate(_ w: WKWebView) {
        if w === web && !quitting { stopReason = "failed"; disconnect() }
    }

    func disconnect() {
        try? input?.fileHandleForWriting.close()
        input = nil
    }

    func finished() {
        disconnect()
        child = nil
        if quitting { NSApp.reply(toApplicationShouldTerminate: true) }
        else if switching {
            switching = false
            web?.removeFromSuperview()
            web = nil
            origin = nil
            start()
        }
        else { ended(stopReason) }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard child != nil else { return .terminateNow }
        quitting = true
        web?.stopLoading()
        window.orderOut(nil)
        disconnect()
        return .terminateLater
    }
}

let app = NSApplication.shared
let delegate = Chat()
app.delegate = delegate
#if QWEN_TEST
app.setActivationPolicy(.prohibited)
#else
app.setActivationPolicy(.regular)
#endif
app.run()
