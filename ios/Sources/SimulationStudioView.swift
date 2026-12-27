import SwiftUI

struct SimulationStudioView: View {
    @Environment(\.dynamicTypeSize) private var systemDynamicTypeSize
    @AppStorage(ForgeAppearance.storageKey) private var appearance = ForgeAppearance.dark.rawValue
    @AppStorage(ForgeTheme.textScaleStorageKey) private var textScale = ForgeTheme.defaultTextScale
    @StateObject private var model = SimulationStudioModel()
    @State private var search = ""
    @State private var catalogTier: ExperimentTier?
    @State private var showsAtlas = false
    @State private var atlasTerm: String?
    @State private var showsCatalogAtlas = false
    @State private var showsCatalogSheet = false
    @State private var preferredColumn = NavigationSplitViewColumn.detail
    @State private var resultPlayback = ResultPlaybackState(frameCount: 1, reduceMotion: true)
    @State private var picture = 0
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    init() {
#if DEBUG
        let environment = ProcessInfo.processInfo.environment
        if environment["FSIM_SHOW_ATLAS"] == "1" {
            _showsAtlas = State(initialValue: true)
        }
        if environment["FSIM_SHOW_CATALOG"] == "1" {
            _preferredColumn = State(initialValue: .sidebar)
            _showsCatalogSheet = State(initialValue: true)
        }
#endif
    }

    var body: some View {
        Group {
            if horizontalSizeClass == .compact {
                NavigationStack { studioDetail }
            } else {
                splitStudio
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .environment(\.dynamicTypeSize, ForgeTheme.dynamicTypeSize(from: systemDynamicTypeSize, for: textScale))
        .background(ForgeTheme.background.ignoresSafeArea())
        .preferredColorScheme((ForgeAppearance(rawValue: appearance) ?? .dark).colorScheme)
        .sheet(isPresented: $showsAtlas, onDismiss: { atlasTerm = nil }) {
            EpistemicAtlasView(highlightedTerm: atlasTerm)
                .presentationDetents([.large])
        }
        .sheet(isPresented: $showsCatalogSheet) {
            compactCatalog
            .presentationDetents([.large])
            .presentationDragIndicator(.visible)
        }
        .onChange(of: scenePhase) { _, phase in
            if phase != .active, model.isRunning { model.cancel() }
        }
        .onChange(of: model.result?.presentationID) { _, _ in
            picture = 0
            resetResultPlayback()
        }
        .onChange(of: picture) { _, _ in
            resetResultPlayback()
        }
        .onChange(of: reduceMotion) { _, enabled in
            resultPlayback.honorReduceMotion(enabled)
        }
        .onReceive(NotificationCenter.default.publisher(for: .runSimulation)) { _ in
            if !model.isRunning { model.run() }
        }
    }

    private var splitStudio: some View {
        NavigationSplitView(preferredCompactColumn: $preferredColumn) {
            catalogSidebar
                .navigationSplitViewColumnWidth(min: 250, ideal: 300, max: 390)
        } detail: {
            studioDetail
        }
        .navigationSplitViewStyle(.balanced)
    }

    private var studioDetail: some View {
        GeometryReader { proxy in
            ZStack {
                ForgeBackground()
                if proxy.size.width >= 1_040 {
                    wideStudio(size: proxy.size)
                } else {
                    compactStudio(size: proxy.size)
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .navigationBarTitleDisplayMode(.inline)
        .toolbar { studioToolbar }
    }

    private var catalogSidebar: some View {
        ZStack {
            ForgeBackground()
            List(selection: Binding(
                get: { Optional(model.selection.id) },
                set: { id in
                    guard let id, let experiment = SimulationCatalog.all.first(where: { $0.id == id }) else { return }
                    model.select(experiment)
                    preferredColumn = .detail
                    if horizontalSizeClass == .compact {
                        showsCatalogSheet = false
                    }
                }
            )) {
                Section {
                    appIdentity
                        .listRowBackground(Color.clear)
                        .listRowInsets(EdgeInsets(top: 8, leading: 4, bottom: 12, trailing: 4))
                }
                ForEach(SimulationCatalog.grouped(query: search), id: \.0) { tier, entries in
                    Section {
                        ForEach(entries) { experiment in
                            CatalogRow(experiment: experiment, selected: experiment.id == model.selection.id)
                                .tag(experiment.id)
                                .listRowBackground(Color.clear)
                        }
                    } header: {
                        HStack {
                            Text(tier.eyebrow)
                            Spacer()
                            Text("\(entries.count)")
                        }
                        .font(.system(size: ForgeTheme.size(10), weight: .bold, design: .monospaced))
                        .foregroundStyle(ForgeTheme.secondary)
                    }
                }
            }
            .scrollContentBackground(.hidden)
            .listStyle(.sidebar)
            .searchable(text: $search, placement: .sidebar, prompt: "Kernel, method, or study")
        }
        .safeAreaInset(edge: .bottom) {
            Button { showsAtlas = true } label: {
                Label("Open the theory atlas", systemImage: "books.vertical")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(SecondaryForgeButtonStyle(tint: ForgeTheme.emerald))
            .padding(12)
            .background(.ultraThinMaterial)
        }
    }

    private var compactCatalog: some View {
        ZStack {
            ForgeBackground()
            VStack(spacing: 0) {
                compactCatalogHeader
                Divider().overlay(ForgeTheme.stroke)
                compactCatalogScopes
                compactCatalogList
                compactCatalogFooter
            }
        }
        .sheet(isPresented: $showsCatalogAtlas) {
            EpistemicAtlasView()
                .presentationDetents([.large])
        }
    }

    private var compactCatalogHeader: some View {
        VStack(spacing: 12) {
            HStack(alignment: .center, spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Simulation catalog")
                        .font(.system(size: ForgeTheme.size(22), weight: .bold, design: .rounded))
                        .foregroundStyle(ForgeTheme.text)
                    Text("\(compactCatalogMatchCount) of \(SimulationCatalog.all.count) on-device kernels")
                        .font(.system(size: ForgeTheme.size(10.5), weight: .semibold, design: .monospaced))
                        .foregroundStyle(ForgeTheme.secondary)
                        .accessibilityIdentifier("catalog-result-count")
                }
                Spacer(minLength: 8)
                Button("Done") { showsCatalogSheet = false }
                    .font(.system(size: ForgeTheme.size(14), weight: .bold, design: .rounded))
                    .buttonStyle(.bordered)
                    .buttonBorderShape(.capsule)
                    .tint(ForgeTheme.emerald)
                    .accessibilityIdentifier("catalog-done-button")
            }

            HStack(spacing: 9) {
                Image(systemName: "magnifyingglass")
                    .foregroundStyle(ForgeTheme.secondary)
                    .accessibilityHidden(true)
                TextField("Search kernel, method, evidence, or study", text: $search)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .submitLabel(.search)
                    .foregroundStyle(ForgeTheme.text)
                    .accessibilityLabel("Search simulation catalog")
                    .accessibilityIdentifier("catalog-search-field")
                if !search.isEmpty {
                    Button {
                        search = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(ForgeTheme.secondary)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Clear catalog search")
                    .accessibilityIdentifier("catalog-clear-search")
                }
            }
            .font(.system(size: ForgeTheme.size(14), design: .rounded))
            .padding(.horizontal, 13)
            .frame(minHeight: 46)
            .background(ForgeTheme.panel.opacity(0.96), in: RoundedRectangle(cornerRadius: 15, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: 15, style: .continuous)
                    .stroke(ForgeTheme.stroke, lineWidth: 1)
            }
        }
        .padding(.horizontal, 16)
        .padding(.top, 14)
        .padding(.bottom, 12)
    }

    private var compactCatalogScopes: some View {
        ScrollView(.horizontal) {
            HStack(spacing: 8) {
                catalogScopeButton(title: "All", count: SimulationCatalog.all.count, tier: nil)
                ForEach(ExperimentTier.allCases) { tier in
                    catalogScopeButton(
                        title: tier.rawValue,
                        count: SimulationCatalog.all.filter { $0.tier == tier }.count,
                        tier: tier
                    )
                }
            }
            .padding(.horizontal, 16)
        }
        .scrollIndicators(.hidden)
        .padding(.vertical, 10)
        .accessibilityIdentifier("catalog-tier-scopes")
    }

    private var compactCatalogList: some View {
        List {
            let groups = SimulationCatalog.grouped(query: search, tier: catalogTier)
            if groups.isEmpty {
                ContentUnavailableView {
                    Label("No simulations found", systemImage: "magnifyingglass")
                } description: {
                    Text("Try another term or show all five catalog tiers.")
                } actions: {
                    Button("Clear filters") {
                        search = ""
                        catalogTier = nil
                    }
                    .buttonStyle(.borderedProminent)
                    .tint(ForgeTheme.emerald)
                    .accessibilityIdentifier("catalog-clear-filters")
                }
                .listRowBackground(Color.clear)
                .listRowSeparator(.hidden)
            } else {
                ForEach(groups, id: \.0) { tier, entries in
                    Section {
                        ForEach(entries) { experiment in
                            Button {
                                selectExperiment(experiment)
                            } label: {
                                CatalogRow(
                                    experiment: experiment,
                                    selected: experiment.id == model.selection.id
                                )
                            }
                            .buttonStyle(.plain)
                            .accessibilityIdentifier("catalog-experiment-\(experiment.id)")
                            .accessibilityHint("Selects this simulation and returns to the studio")
                            .listRowBackground(Color.clear)
                        }
                    } header: {
                        HStack {
                            Text(tier.eyebrow)
                            Text(tier.rawValue)
                            Spacer()
                            Text("\(entries.count)")
                        }
                        .font(.system(size: ForgeTheme.size(9.5), weight: .bold, design: .monospaced))
                        .foregroundStyle(ForgeTheme.secondary)
                    }
                }
            }
        }
        .scrollContentBackground(.hidden)
        .listStyle(.plain)
    }

    private var compactCatalogFooter: some View {
        Button { showsCatalogAtlas = true } label: {
            HStack(spacing: 10) {
                Image(systemName: "books.vertical")
                VStack(alignment: .leading, spacing: 1) {
                    Text("Theory Atlas")
                        .font(.system(size: ForgeTheme.size(13), weight: .bold, design: .rounded))
                    Text("Evidence colors, layers, and the Five Explicits")
                        .font(.system(size: ForgeTheme.size(10.5), design: .rounded))
                }
                Spacer()
                Image(systemName: "chevron.right")
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .buttonStyle(SecondaryForgeButtonStyle(tint: ForgeTheme.emerald))
        .accessibilityIdentifier("catalog-theory-atlas")
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .background(.ultraThinMaterial)
        .overlay(alignment: .top) { Rectangle().fill(ForgeTheme.stroke).frame(height: 1) }
    }

    private var compactCatalogMatchCount: Int {
        SimulationCatalog.filtered(query: search, tier: catalogTier).count
    }

    private func catalogScopeButton(
        title: String,
        count: Int,
        tier: ExperimentTier?
    ) -> some View {
        let isSelected = catalogTier == tier
        return Button {
            catalogTier = tier
        } label: {
            HStack(spacing: 6) {
                Text(title)
                Text("\(count)")
                    .font(.system(size: ForgeTheme.size(9), weight: .bold, design: .monospaced))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background((isSelected ? Color.black : ForgeTheme.secondary).opacity(0.12), in: Capsule())
            }
            .font(.system(size: ForgeTheme.size(11.5), weight: .bold, design: .rounded))
            .foregroundStyle(isSelected ? Color.black : ForgeTheme.text)
            .padding(.horizontal, 12)
            .frame(minHeight: 36)
            .background(isSelected ? ForgeTheme.emerald : ForgeTheme.panel, in: Capsule())
            .overlay(Capsule().stroke(isSelected ? ForgeTheme.emerald : ForgeTheme.stroke, lineWidth: 1))
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier(tier.map { "catalog-scope-\($0.rawValue)" } ?? "catalog-scope-all")
        .accessibilityLabel("\(title), \(count) simulations")
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }

    private func selectExperiment(_ experiment: SimulationExperiment) {
        model.select(experiment)
        preferredColumn = .detail
        if horizontalSizeClass == .compact {
            showsCatalogSheet = false
        }
    }

    private var appIdentity: some View {
        HStack(spacing: 12) {
            Image("MonsterIcon")
                .resizable()
                .scaledToFill()
                .frame(width: 58, height: 58)
                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 14).stroke(ForgeTheme.emerald.opacity(0.45)))
            VStack(alignment: .leading, spacing: 3) {
                FrankenSimWordmark()
                Text("SIMULATION_STUDIO")
                    .font(.system(size: ForgeTheme.size(9.5), weight: .bold, design: .monospaced))
                    .kerning(1.4)
                    .foregroundStyle(ForgeTheme.secondary)
            }
        }
    }

    @ToolbarContentBuilder private var studioToolbar: some ToolbarContent {
        if horizontalSizeClass == .compact {
            ToolbarItem(placement: .topBarLeading) {
                Button { showsCatalogSheet = true } label: {
                    Image(systemName: "square.grid.2x2")
                }
                .accessibilityLabel("Kernel catalog")
            }
        }
        ToolbarItem(placement: .principal) {
            FrankenSimWordmark()
                .frame(maxWidth: 170)
        }
        ToolbarItem(placement: .primaryAction) {
            HStack(spacing: 2) {
                ForgeAppearanceButton(selection: $appearance)
                Button { showsAtlas = true } label: { Image(systemName: "info.circle") }
                    .accessibilityLabel("Theory atlas")
            }
        }
    }

    private func compactStudio(size: CGSize) -> some View {
        ScrollView {
            VStack(spacing: 14) {
                compactKernelChooser
                simulationSurface(canvasHeight: min(360, max(232, size.height * 0.31)))
                if size.width >= 700 {
                    HStack(alignment: .top, spacing: 14) {
                        VStack(spacing: 14) {
                            controls
                            if let error = model.errorMessage { errorCard(error) }
                            resultSummary
                        }
                        evidenceCard
                    }
                } else {
                    if let error = model.errorMessage { errorCard(error) }
                    resultSummary
                    evidenceCard
                    kernelDetails
                }
            }
            .frame(maxWidth: 820)
            .padding(.horizontal, 14)
            .padding(.vertical, 12)
            .padding(.bottom, size.width < 700 ? 8 : 0)
            .frame(maxWidth: .infinity)
        }
        .scrollIndicators(.hidden)
        .safeAreaInset(edge: .bottom, spacing: 0) {
            if size.width < 700 {
                compactRunDock
            }
        }
    }

    private func wideStudio(size: CGSize) -> some View {
        HStack(alignment: .top, spacing: 16) {
            VStack(spacing: 14) {
                experimentHeader
                simulationSurface(canvasHeight: nil)
                controls
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            ScrollView {
                VStack(spacing: 14) {
                    if let error = model.errorMessage { errorCard(error) }
                    resultSummary
                    evidenceCard
                    kernelDetails
                }
            }
            .scrollIndicators(.hidden)
            .frame(width: min(380, size.width * 0.31))
        }
        .padding(18)
    }

    private var accent: Color { ForgeTheme.accent(model.selection.accent) }

    private var pictures: [ResultLayout.Picture] { model.result?.decoded?.pictures ?? [] }

    /// The image on show, when it has more than one frame.
    private var film: DecodedResult.Field? {
        guard pictures.indices.contains(picture), let field = model.result?.decoded?.field(pictures[picture].image),
              field.frames > 1 else { return nil }
        return field
    }

    private func simulationSurface(canvasHeight: CGFloat?) -> some View {
        TimelineView(
            .animation(
                minimumInterval: resultPlayback.minimumInterval,
                paused: film == nil || !resultPlayback.isPlaying || reduceMotion
            )
        ) { timeline in
            VStack(spacing: 10) {
                NativeSimulationCanvas(
                    result: model.result,
                    accent: accent,
                    isRunning: model.isRunning,
                    picture: picture,
                    frame: film == nil ? 0 : resultPlayback.displayedFrame(at: timeline.date)
                )
                .frame(height: canvasHeight)
                .frame(maxHeight: canvasHeight == nil ? .infinity : nil)

                if pictures.count > 1 { pictureChooser }
                if let film { resultPlaybackControls(for: film, date: timeline.date) }
            }
            .frame(maxHeight: canvasHeight == nil ? .infinity : nil)
        }
    }

    private var pictureChooser: some View {
        HStack(spacing: 10) {
            Text("PICTURE \(picture + 1) / \(pictures.count)")
                .font(.system(size: ForgeTheme.size(9.5), weight: .bold, design: .monospaced))
                .foregroundStyle(ForgeTheme.secondary)
            Menu {
                Picker("Picture", selection: $picture) {
                    ForEach(pictures.indices, id: \.self) { Text(pictures[$0].title).tag($0) }
                }
            } label: {
                HStack(spacing: 6) {
                    Text(pictures.indices.contains(picture) ? pictures[picture].title : "").lineLimit(1)
                    Image(systemName: "chevron.up.chevron.down").imageScale(.small)
                }
                .font(.system(size: ForgeTheme.size(12.5), weight: .semibold, design: .rounded))
                .frame(minHeight: 44)
                .contentShape(Rectangle())
            }
            .tint(accent)
            .accessibilityIdentifier("result-picture-chooser")
            Spacer(minLength: 0)
        }
    }

    private func resultPlaybackControls(for result: DecodedResult.Field, date: Date) -> some View {
        let frame = resultPlayback.displayedFrame(at: date)
        return VStack(spacing: 9) {
            HStack(spacing: 10) {
                panelLabel("RESULT PLAYBACK")
                Spacer(minLength: 6)
                Text("\(result.frameWord.uppercased()) \(frame + 1) / \(result.frames)")
                    .font(.system(size: ForgeTheme.size(9.5), weight: .bold, design: .monospaced))
                    .foregroundStyle(accent)
                    .contentTransition(.numericText())

                Menu {
                    ForEach(ResultPlaybackState.availableRates, id: \.self) { rate in
                        Button {
                            resultPlayback.setRate(rate)
                        } label: {
                            if resultPlayback.rate == rate {
                                Label(playbackRateLabel(rate), systemImage: "checkmark")
                            } else {
                                Text(playbackRateLabel(rate))
                            }
                        }
                    }
                } label: {
                    Label(playbackRateLabel(resultPlayback.rate), systemImage: "speedometer")
                        .font(.system(size: ForgeTheme.size(11), weight: .semibold, design: .rounded))
                }
                .accessibilityIdentifier("result-playback-speed")
                .accessibilityLabel("Playback speed")
                .accessibilityValue(playbackRateLabel(resultPlayback.rate))
            }

            HStack(spacing: 9) {
                Button {
                    resultPlayback.restart(reduceMotion: reduceMotion)
                } label: {
                    Image(systemName: "backward.end.fill")
                        .frame(width: 28, height: 28)
                }
                .buttonStyle(.bordered)
                .tint(accent)
                .accessibilityIdentifier("result-playback-restart")
                .accessibilityLabel("Restart result playback")

                Button {
                    resultPlayback.toggle(reduceMotion: reduceMotion)
                } label: {
                    Label(
                        resultPlayback.isPlaying ? "Pause" : "Play",
                        systemImage: resultPlayback.isPlaying ? "pause.fill" : "play.fill"
                    )
                    .frame(minWidth: 54)
                }
                .buttonStyle(.borderedProminent)
                .tint(accent)
                .disabled(reduceMotion)
                .accessibilityIdentifier("result-playback-toggle")
                .accessibilityLabel(
                    resultPlayback.isPlaying ? "Pause result playback" : "Play result playback"
                )
                .accessibilityHint(
                    reduceMotion
                        ? "Reduce Motion is on; use the frame slider to inspect the result"
                        : "Plays or pauses the computed result frames"
                )

                Slider(
                    value: Binding(
                        get: { Double(resultPlayback.displayedFrame(at: date)) },
                        set: { resultPlayback.seek(to: Int($0.rounded())) }
                    ),
                    in: 0...Double(result.frames - 1),
                    step: 1,
                    onEditingChanged: { editing in
                        if editing { resultPlayback.pause() }
                    }
                )
                .tint(accent)
                .accessibilityIdentifier("result-playback-slider")
                .accessibilityLabel("Result \(result.frameWord)")
                .accessibilityValue("\(result.frameWord.capitalized) \(frame + 1) of \(result.frames)")
            }

            if reduceMotion {
                Text("Reduce Motion is on · scrub the frames manually")
                    .font(.system(size: ForgeTheme.size(10.5), design: .rounded))
                    .foregroundStyle(ForgeTheme.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(12)
        .background(ForgeTheme.panel.opacity(0.94), in: RoundedRectangle(cornerRadius: 18, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .stroke(accent.opacity(0.36), lineWidth: 1)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("result-playback-controls")
    }

    private func playbackRateLabel(_ rate: Double) -> String {
        rate == rate.rounded()
            ? "\(Int(rate))×"
            : String(format: "%.1f×", rate)
    }

    private func resetResultPlayback() {
        guard let film else {
            resultPlayback = ResultPlaybackState(frameCount: 1, reduceMotion: true)
            return
        }
        resultPlayback = ResultPlaybackState(
            frameCount: film.frames,
            reduceMotion: reduceMotion
        )
    }

    private var compactKernelChooser: some View {
        Button { showsCatalogSheet = true } label: {
            HStack(spacing: 13) {
                Image(systemName: model.selection.symbol)
                    .font(.system(size: ForgeTheme.size(22), weight: .semibold))
                    .foregroundStyle(accent)
                    .frame(width: 44, height: 44)
                    .background(accent.opacity(0.11), in: RoundedRectangle(cornerRadius: 13))

                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 7) {
                        Text(model.selection.tier.eyebrow)
                        Text(model.selection.kernel)
                            .foregroundStyle(ForgeTheme.secondary)
                    }
                    .font(.system(size: ForgeTheme.size(9.5), weight: .bold, design: .monospaced))
                    .kerning(1)
                    .foregroundStyle(accent)

                    Text(model.selection.name)
                        .font(.system(size: ForgeTheme.size(20), weight: .bold, design: .rounded))
                        .foregroundStyle(ForgeTheme.text)
                        .lineLimit(1)
                        .minimumScaleFactor(0.72)

                    Text(model.selection.subtitle)
                        .font(.system(size: ForgeTheme.size(12), design: .rounded))
                        .foregroundStyle(ForgeTheme.secondary)
                        .lineLimit(1)
                }

                Spacer(minLength: 4)

                VStack(alignment: .trailing, spacing: 6) {
                    Text(model.selection.evidence.rawValue)
                        .font(.system(size: ForgeTheme.size(9), weight: .bold, design: .rounded))
                        .foregroundStyle(evidenceColor)
                    HStack(spacing: 4) {
                        Text("All 44")
                        Image(systemName: "chevron.right")
                    }
                    .font(.system(size: ForgeTheme.size(10.5), weight: .semibold, design: .rounded))
                    .foregroundStyle(accent)
                }
            }
            .padding(14)
            .background(ForgeTheme.panel.opacity(0.94), in: RoundedRectangle(cornerRadius: 20, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: 20, style: .continuous)
                    .stroke(accent.opacity(0.38), lineWidth: 1)
            }
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("compact-kernel-chooser")
        .accessibilityLabel("Choose a simulation. Current selection: \(model.selection.name)")
        .accessibilityHint("Opens all 44 on-device experiments")
    }

    private var compactRunDock: some View {
        VStack(spacing: 9) {
            HStack(spacing: 10) {
                Text("COMPUTE")
                    .font(.system(size: ForgeTheme.size(9), weight: .bold, design: .monospaced))
                    .kerning(1.1)
                    .foregroundStyle(ForgeTheme.secondary)
                Text(compactRunStatus)
                    .font(.system(size: ForgeTheme.size(9), weight: .bold, design: .monospaced))
                    .kerning(0.8)
                    .foregroundStyle(model.isRunning ? ForgeTheme.amber : accent)
                Picker("Compute budget", selection: $model.quality) {
                    Text("Quick").tag(0.12)
                    Text("Balanced").tag(0.55)
                    Text("Deep").tag(0.92)
                }
                .pickerStyle(.segmented)
                .disabled(model.isRunning)
            }

            HStack(spacing: 10) {
                Button {
                    model.isRunning ? model.cancel() : model.run()
                } label: {
                    HStack(spacing: 8) {
                        Image(systemName: model.isRunning ? "stop.fill" : "bolt.fill")
                        Text(model.isRunning ? "Stop simulation" : "Run \(model.selection.name)")
                    }
                    .lineLimit(1)
                    .minimumScaleFactor(0.72)
                    .frame(maxWidth: .infinity)
                    .transaction { transaction in
                        transaction.disablesAnimations = true
                    }
                }
                .buttonStyle(PrimaryForgeButtonStyle(tint: model.isRunning ? ForgeTheme.coral : accent))
                .accessibilityIdentifier("compact-run-button")
                .accessibilityLabel(model.isRunning ? "Stop simulation" : "Run \(model.selection.name)")
                .accessibilityValue(compactRunStatus.capitalized)
                .accessibilityHint(
                    model.isRunning
                        ? "Stops the current on-device simulation"
                        : "Runs the selected simulation on this device"
                )

                Button { model.randomizeSeed() } label: {
                    Image(systemName: "dice")
                        .frame(width: 44, height: 44)
                }
                .buttonStyle(SecondaryForgeButtonStyle(tint: ForgeTheme.cyan))
                .disabled(model.isRunning)
                .accessibilityIdentifier("compact-seed-button")
                .accessibilityLabel("Choose a new seed")
                .accessibilityHint("Clears the current result without starting a run")
            }
        }
        .padding(.horizontal, 14)
        .padding(.top, 10)
        .padding(.bottom, 8)
        .frame(maxWidth: .infinity)
        .background(.ultraThinMaterial)
        .overlay(alignment: .top) { Rectangle().fill(ForgeTheme.stroke).frame(height: 1) }
        .accessibilityElement(children: .contain)
    }

    private var compactRunStatus: String {
        if model.isRunning { return "running" }
        return model.result == nil ? "ready" : "completed"
    }

    private var experimentHeader: some View {
        HStack(alignment: .top, spacing: 13) {
            Image(systemName: model.selection.symbol)
                .font(.system(size: ForgeTheme.size(24), weight: .semibold))
                .foregroundStyle(accent)
                .frame(width: 42, height: 42)
                .background(accent.opacity(0.10), in: RoundedRectangle(cornerRadius: 12))
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    Text(model.selection.tier.eyebrow)
                        .font(.system(size: ForgeTheme.size(9.5), weight: .bold, design: .monospaced))
                        .kerning(1.4)
                        .foregroundStyle(accent)
                    Text(model.selection.kernel)
                        .font(.system(size: ForgeTheme.size(9.5), design: .monospaced))
                        .foregroundStyle(ForgeTheme.secondary)
                        .lineLimit(1)
                }
                Text(model.selection.name)
                    .font(.system(size: ForgeTheme.size(25), weight: .bold, design: .rounded))
                    .foregroundStyle(ForgeTheme.text)
                    .lineLimit(2)
                    .minimumScaleFactor(0.78)
                Text(model.selection.subtitle)
                    .font(.system(size: ForgeTheme.size(14), weight: .medium, design: .rounded))
                    .foregroundStyle(ForgeTheme.secondary)
            }
            Spacer(minLength: 4)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var controls: some View {
        ForgePanel(accent: accent) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 12) { controlContents }
                VStack(alignment: .leading, spacing: 12) { controlContents }
            }
        }
    }

    @ViewBuilder private var controlContents: some View {
        Picker("Compute budget", selection: $model.quality) {
            Text("Quick").tag(0.12)
            Text("Balanced").tag(0.55)
            Text("Deep").tag(0.92)
        }
        .pickerStyle(.segmented)
        .frame(maxWidth: 360)
        .disabled(model.isRunning)

        HStack(spacing: 9) {
            Button {
                model.isRunning ? model.cancel() : model.run()
            } label: {
                Label(model.isRunning ? "Stop" : "Run kernel", systemImage: model.isRunning ? "stop.fill" : "bolt.fill")
            }
            .buttonStyle(PrimaryForgeButtonStyle(tint: model.isRunning ? ForgeTheme.coral : accent))

            Button { model.randomizeSeed() } label: {
                Label("New seed", systemImage: "dice")
            }
            .buttonStyle(SecondaryForgeButtonStyle(tint: ForgeTheme.cyan))
            .disabled(model.isRunning)
        }
    }

    @ViewBuilder private var resultSummary: some View {
        if let result = model.result {
            ForgePanel(accent: accent) {
                VStack(alignment: .leading, spacing: 12) {
                    panelLabel("RUN RECEIPT")
                    HStack(spacing: 16) {
                        Metric(value: result.elapsedText, label: "wall time")
                        Divider().overlay(ForgeTheme.stroke)
                        Metric(value: result.payloadSummary, label: "native payload")
                    }
                    Text("seed 0x\(String(result.seed, radix: 16, uppercase: true)) · schema 1 · entirely on this device")
                        .font(.system(size: ForgeTheme.size(10.5), design: .monospaced))
                        .foregroundStyle(ForgeTheme.secondary)
                    if result.shape != .pcm,
                       let snapshot = try? SimulationRunSnapshot(
                           result: result,
                           experiment: model.selection
                       )
                    {
                        ShareLink(
                            item: SimulationRunSnapshotFile(snapshot: snapshot),
                            preview: SharePreview(snapshot.filename)
                        ) {
                            Label("Share run data", systemImage: "square.and.arrow.up")
                        }
                        .buttonStyle(SecondaryForgeButtonStyle(tint: ForgeTheme.cyan))
                        .accessibilityHint(
                            "Exports every number with its name and unit and the evidence boundary as JSON"
                        )
                    }
                }
            }
            if let decoded = result.decoded {
                ForgePanel(accent: accent) {
                    VStack(alignment: .leading, spacing: 12) {
                        HStack {
                            panelLabel("THE NUMBERS")
                            Spacer()
                            Text("Tap any term for its definition")
                                .font(.system(size: ForgeTheme.size(9.5), design: .rounded))
                                .foregroundStyle(ForgeTheme.secondary)
                        }
                        if let guide = CampaignPictureGuide.disclosure(for: model.selection.id) {
                            VStack(alignment: .leading, spacing: 4) {
                                Text(guide.subjectSummary)
                                    .font(.system(size: ForgeTheme.size(11.5), design: .rounded))
                                    .foregroundStyle(ForgeTheme.text)
                                if let kernelNote = guide.additionalKernelOutputNote {
                                    Text(kernelNote)
                                        .font(.system(size: ForgeTheme.size(10.5), design: .rounded))
                                        .foregroundStyle(ForgeTheme.secondary)
                                }
                            }
                            .fixedSize(horizontal: false, vertical: true)
                            Divider().overlay(ForgeTheme.stroke)
                        }
                        ResultNumbers(result: decoded) { term in
                            atlasTerm = term
                            showsAtlas = true
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("result-numbers")
            }
        }
    }

    private var evidenceCard: some View {
        ForgePanel(accent: evidenceColor) {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    panelLabel("EVIDENCE BOUNDARY")
                    Spacer()
                    Label(model.selection.evidence.rawValue, systemImage: evidenceSymbol)
                        .font(.system(size: ForgeTheme.size(10.5), weight: .bold, design: .rounded))
                        .foregroundStyle(evidenceColor)
                }
                Text(model.selection.explanation)
                    .font(.system(size: ForgeTheme.size(14), design: .rounded))
                    .foregroundStyle(ForgeTheme.text)
                    .fixedSize(horizontal: false, vertical: true)
                Divider().overlay(ForgeTheme.stroke)
                Label(model.selection.noClaim, systemImage: "hand.raised")
                    .font(.system(size: ForgeTheme.size(12.5), design: .rounded))
                    .foregroundStyle(ForgeTheme.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var kernelDetails: some View {
        let receiptSeed = model.result?.seed ?? model.seed
        let receiptQuality = model.result?.quality ?? model.quality
        return ForgePanel(accent: ForgeTheme.violet) {
            VStack(alignment: .leading, spacing: 10) {
                panelLabel("FIVE EXPLICITS")
                detailRow("units", model.result?.decoded?.units ?? "stated with each number")
                detailRow("seed", "0x\(String(receiptSeed, radix: 16, uppercase: true))")
                detailRow("budget", receiptQuality < 0.3 ? "quick" : receiptQuality < 0.8 ? "balanced" : "deep")
                detailRow("version", "kernels of \(NativeSimulationKernel.commit)")
                detailRow("capability", model.selection.kernel)
            }
        }
    }

    private var evidenceColor: Color {
        switch model.selection.evidence {
        case .verified: ForgeTheme.emerald
        case .estimated: ForgeTheme.amber
        case .mixed: ForgeTheme.violet
        case .numerical: ForgeTheme.cyan
        }
    }

    private var evidenceSymbol: String {
        switch model.selection.evidence {
        case .verified: "checkmark.seal.fill"
        case .estimated: "waveform.badge.magnifyingglass"
        case .mixed: "circle.lefthalf.filled"
        case .numerical: "function"
        }
    }

    private func panelLabel(_ text: String) -> some View {
        Text(text)
            .font(.system(size: ForgeTheme.size(10.5), weight: .bold, design: .monospaced))
            .kerning(1.45)
            .foregroundStyle(ForgeTheme.secondary)
    }

    private func detailRow(_ name: String, _ value: String) -> some View {
        HStack {
            Text(name.capitalized).foregroundStyle(ForgeTheme.secondary)
            Spacer()
            Text(value).foregroundStyle(ForgeTheme.text)
        }
        .font(.system(size: ForgeTheme.size(12), design: .rounded))
    }

    private func errorCard(_ message: String) -> some View {
        ForgePanel(accent: ForgeTheme.coral) {
            Label(message, systemImage: "exclamationmark.triangle.fill")
                .font(.system(size: ForgeTheme.size(13), design: .rounded))
                .foregroundStyle(ForgeTheme.text)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

private struct CatalogRow: View {
    let experiment: SimulationExperiment
    let selected: Bool

    var body: some View {
        HStack(spacing: 11) {
            Image(systemName: experiment.symbol)
                .font(.system(size: ForgeTheme.size(15), weight: .semibold))
                .foregroundStyle(ForgeTheme.accent(experiment.accent))
                .frame(width: 30, height: 30)
                .background(ForgeTheme.accent(experiment.accent).opacity(0.09), in: RoundedRectangle(cornerRadius: 9))
            VStack(alignment: .leading, spacing: 2) {
                Text(experiment.name)
                    .font(.system(size: ForgeTheme.size(13.5), weight: .semibold, design: .rounded))
                    .foregroundStyle(ForgeTheme.text)
                    .lineLimit(2)
                Text(experiment.subtitle)
                    .font(.system(size: ForgeTheme.size(10.5), design: .rounded))
                    .foregroundStyle(ForgeTheme.secondary)
                    .lineLimit(2)
                Text("\(experiment.kernel) · \(experiment.evidence.rawValue)")
                    .font(.system(size: ForgeTheme.size(8.5), weight: .semibold, design: .monospaced))
                    .foregroundStyle(ForgeTheme.accent(experiment.accent))
                    .lineLimit(1)
            }
            Spacer(minLength: 2)
            if selected { Circle().fill(ForgeTheme.emerald).frame(width: 6, height: 6) }
        }
        .padding(.vertical, 4)
        .contentShape(Rectangle())
    }
}

private struct Metric: View {
    let value: String
    let label: String

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(value)
                .font(.system(size: ForgeTheme.size(14), weight: .bold, design: .rounded))
                .foregroundStyle(ForgeTheme.text)
                .lineLimit(2)
                .minimumScaleFactor(0.76)
            Text(label.uppercased())
                .font(.system(size: ForgeTheme.size(9), weight: .bold, design: .monospaced))
                .foregroundStyle(ForgeTheme.secondary)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct EpistemicAtlasView: View {
    let highlightedTerm: String?
    @Environment(\.dismiss) private var dismiss
    @State private var query = ""
    @State private var selectedCategory: QuantityDefinition.Category?

    init(highlightedTerm: String? = nil) {
        self.highlightedTerm = highlightedTerm
    }

    private var highlightedDefinition: QuantityDefinition? {
        highlightedTerm.flatMap(TheoryAtlasGlossary.definition(for:))
    }

    var body: some View {
        NavigationStack {
            ZStack {
                ForgeBackground()
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 14) {
                        if let term = highlightedTerm, let def = highlightedDefinition {
                            highlightedCard(term: term, definition: def)
                        }

                        if query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && selectedCategory == nil {
                            sectionHeader("ARCHITECTURE & EVIDENCE")
                            atlasCard("Seven layers", "SUBSTRATE → BEDROCK → MORPH → FLUX → ASCENT → LUMEN → HELM", "From hardware and deterministic numerics through geometry, physics, optimization, rendering, and orchestration.", .cyan)
                            atlasCard("The Three Colors", "VERIFIED · VALIDATED · ESTIMATED", "Evidence composes conservatively. A weaker required ingredient can never be laundered into a stronger claim.", .emerald)
                            atlasCard("The Five Explicits", "UNITS · SEEDS · BUDGETS · VERSIONS · CAPABILITIES", "Every operation names the context required to reproduce and interpret it.", .violet)
                            atlasCard("The Gauntlet", "G0 LAWS → G5 DETERMINISM", "Properties, manufactured solutions, benchmarks, metamorphic checks, cancellation storms, and replay audits.", .amber)
                            atlasCard("Design Ledger", "CONTENT-ADDRESSED LINEAGE", "A result is useful only when its inputs, operation, budget, machine, and evidence can be reconstructed.", .coral)
                        }

                        sectionHeader("QUANTITY GLOSSARY · \(TheoryAtlasGlossary.definitions.count) TOPICS")
                        categoryScopes
                        let matches = TheoryAtlasGlossary.filtered(query: query, category: selectedCategory)
                        if matches.isEmpty {
                            Text("No glossary definition matches \"\(query)\".")
                                .font(.system(size: ForgeTheme.size(13), design: .rounded))
                                .foregroundStyle(ForgeTheme.secondary)
                                .padding(.vertical, 12)
                        } else {
                            ForEach(matches) { def in
                                glossaryCard(def, emphasized: def.id == highlightedDefinition?.id)
                            }
                        }
                    }
                    .padding(16)
                    .frame(maxWidth: 820)
                    .frame(maxWidth: .infinity)
                }
            }
            .navigationTitle("Theory Atlas")
            .searchable(text: $query, prompt: "Look up any result quantity")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } }
            }
        }
    }

    private func sectionHeader(_ title: String) -> some View {
        Text(title)
            .font(.system(size: ForgeTheme.size(10.5), weight: .bold, design: .monospaced))
            .kerning(1.3)
            .foregroundStyle(ForgeTheme.secondary)
            .padding(.top, 4)
    }

    private var categoryScopes: some View {
        ScrollView(.horizontal) {
            HStack(spacing: 8) {
                scopeChip(title: "All", selected: selectedCategory == nil) { selectedCategory = nil }
                ForEach(QuantityDefinition.Category.allCases) { category in
                    scopeChip(title: category.rawValue, selected: selectedCategory == category) {
                        selectedCategory = category
                    }
                }
            }
        }
        .scrollIndicators(.hidden)
    }

    private func scopeChip(title: String, selected: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(title)
                .font(.system(size: ForgeTheme.size(11.5), weight: .semibold, design: .rounded))
                .foregroundStyle(selected ? Color.black : ForgeTheme.text)
                .padding(.horizontal, 12)
                .frame(minHeight: 34)
                .background(selected ? ForgeTheme.emerald : ForgeTheme.panel, in: Capsule())
                .overlay(Capsule().stroke(selected ? ForgeTheme.emerald : ForgeTheme.stroke, lineWidth: 1))
        }
        .buttonStyle(.plain)
    }

    private func highlightedCard(term: String, definition: QuantityDefinition) -> some View {
        ForgePanel(accent: ForgeTheme.emerald) {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("FROM YOUR RESULT")
                        .font(.system(size: ForgeTheme.size(9.5), weight: .bold, design: .monospaced))
                        .kerning(1.2)
                        .foregroundStyle(ForgeTheme.emerald)
                    Spacer()
                    Text(definition.category.rawValue.uppercased())
                        .font(.system(size: ForgeTheme.size(9.5), weight: .semibold, design: .monospaced))
                        .foregroundStyle(ForgeTheme.secondary)
                }
                Text(term)
                    .font(.system(size: ForgeTheme.size(20), weight: .bold, design: .rounded))
                    .foregroundStyle(ForgeTheme.text)
                if term.caseInsensitiveCompare(definition.term) != .orderedSame {
                    Text("Topic: \(definition.term)")
                        .font(.system(size: ForgeTheme.size(11), weight: .semibold, design: .monospaced))
                        .foregroundStyle(ForgeTheme.cyan)
                }
                Text(definition.summary)
                    .font(.system(size: ForgeTheme.size(14), design: .rounded))
                    .foregroundStyle(ForgeTheme.text)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .accessibilityIdentifier("atlas-highlighted-quantity")
    }

    private func glossaryCard(_ def: QuantityDefinition, emphasized: Bool) -> some View {
        ForgePanel(accent: emphasized ? ForgeTheme.emerald : ForgeTheme.cyan) {
            VStack(alignment: .leading, spacing: 7) {
                HStack(alignment: .firstTextBaseline) {
                    Text(def.term)
                        .font(.system(size: ForgeTheme.size(16), weight: .bold, design: .rounded))
                        .foregroundStyle(ForgeTheme.text)
                    if let unit = def.unitHint, !unit.isEmpty {
                        Text("(\(unit))")
                            .font(.system(size: ForgeTheme.size(11), weight: .semibold, design: .monospaced))
                            .foregroundStyle(ForgeTheme.cyan)
                    }
                    Spacer()
                    Text(def.category.rawValue)
                        .font(.system(size: ForgeTheme.size(9.5), weight: .semibold, design: .monospaced))
                        .foregroundStyle(ForgeTheme.secondary)
                }
                Text(def.summary)
                    .font(.system(size: ForgeTheme.size(13.5), design: .rounded))
                    .foregroundStyle(ForgeTheme.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                if !def.aliases.isEmpty {
                    Text("Also appears as: \(def.aliases.prefix(6).joined(separator: ", "))\(def.aliases.count > 6 ? " (+\(def.aliases.count - 6) more)" : "")")
                        .font(.system(size: ForgeTheme.size(10.5), design: .rounded))
                        .foregroundStyle(ForgeTheme.secondary.opacity(0.8))
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func atlasCard(_ title: String, _ formula: String, _ body: String, _ accent: AccentFamily) -> some View {
        ForgePanel(accent: ForgeTheme.accent(accent)) {
            VStack(alignment: .leading, spacing: 9) {
                Text(title)
                    .font(.system(size: ForgeTheme.size(21), weight: .bold, design: .rounded))
                    .foregroundStyle(ForgeTheme.text)
                Text(formula)
                    .font(.system(size: ForgeTheme.size(10.5), weight: .bold, design: .monospaced))
                    .kerning(1.1)
                    .foregroundStyle(ForgeTheme.accent(accent))
                Text(body)
                    .font(.system(size: ForgeTheme.size(14), design: .rounded))
                    .foregroundStyle(ForgeTheme.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}
