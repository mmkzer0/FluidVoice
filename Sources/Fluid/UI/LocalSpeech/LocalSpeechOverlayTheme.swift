import MiniTheme
import SwiftUI

/// Equatable static surface for the live recording overlay when MiniTheme overlay styling is enabled.
/// Because this view is pure value-typed `Equatable`, 94 Hz waveform updates inside `BottomOverlayView`
/// never re-render the background geometry, border, or shadow layers.
struct MiniThemedOverlayBackground: View, Equatable {
    let layout: MiniLayoutStyle
    let palette: MiniPaletteTokens
    let isDarkStyle: Bool
    let cornerRadius: CGFloat
    let castsShadow: Bool
    let showsBorder: Bool
    let isPill: Bool

    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.colorSchemeContrast) private var contrast

    static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.layout == rhs.layout &&
            lhs.palette == rhs.palette &&
            lhs.isDarkStyle == rhs.isDarkStyle &&
            lhs.cornerRadius == rhs.cornerRadius &&
            lhs.castsShadow == rhs.castsShadow &&
            lhs.showsBorder == rhs.showsBorder &&
            lhs.isPill == rhs.isPill
    }

    /// Always keep a rich high-contrast HUD surface behind the overlay's light caption and control icons,
    /// using `palette.surface` on dark themes and `palette.ink` (deep plum/charcoal) on light themes.
    private var hudSurfaceColor: Color {
        self.isDarkStyle ? self.palette.surface.color : self.palette.ink.color
    }

    private var hudOutlineColor: Color {
        if self.layout.isExpressive {
            return self.isDarkStyle ? self.palette.graphicOutline.color : self.palette.accent.color
        }
        return self.isDarkStyle ? self.palette.border.color : self.palette.accent.color.opacity(0.65)
    }

    private var hudBackplateColor: Color {
        if self.layout == .expressiveEditorial {
            return self.palette.accent.color
        }
        return self.palette.graphicShadow.color
    }

    var body: some View {
        if self.layout.isExpressive {
            self.expressiveSurface
        } else {
            self.classicSurface
        }
    }

    private var classicSurface: some View {
        let shape = RoundedRectangle(cornerRadius: self.cornerRadius, style: .continuous)
        return ZStack {
            shape
                .fill(self.hudSurfaceColor.opacity(self.reduceTransparency ? 1.0 : 0.94))
                .overlay {
                    shape
                        .fill(
                            LinearGradient(
                                colors: [
                                    self.palette.accent.color.opacity(self.isDarkStyle ? 0.14 : 0.18),
                                    Color.clear,
                                ],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                        )
                        .allowsHitTesting(false)
                }
                .shadow(
                    color: self.castsShadow ? Color.black.opacity(0.36) : .clear,
                    radius: self.castsShadow ? 14 : 0,
                    x: 0,
                    y: self.castsShadow ? 7 : 0
                )

            if self.showsBorder {
                shape
                    .strokeBorder(
                        LinearGradient(
                            colors: [
                                self.palette.accent.color.opacity(self.contrast == .increased ? 0.9 : 0.52),
                                self.hudOutlineColor.opacity(self.contrast == .increased ? 0.95 : 0.72),
                            ],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        ),
                        lineWidth: self.contrast == .increased ? 1.5 : 1.0
                    )
                    .allowsHitTesting(false)
            }
        }
    }

    private var expressiveSurface: some View {
        let chamfer: CGFloat = self.isPill ? min(6, self.cornerRadius * 0.45) : 9
        let shape = ChamferedRectShape(
            topLeft: self.isPill ? chamfer : 0,
            topRight: chamfer,
            bottomRight: self.isPill ? chamfer : 0,
            bottomLeft: chamfer
        )
        let offsetX: CGFloat = self.isPill ? 2.5 : 3.5
        let offsetY: CGFloat = self.isPill ? 2.5 : 3.5

        return ZStack {
            // Hard offset ink/accent backplate (no blur, zero GPU shadow pass overhead).
            shape
                .fill(self.hudBackplateColor)
                .offset(x: offsetX, y: offsetY)
                .allowsHitTesting(false)

            // Primary HUD body
            shape
                .fill(self.hudSurfaceColor)
                .overlay(alignment: .leading) {
                    if !self.isPill {
                        Rectangle()
                            .fill(self.palette.accent.color)
                            .frame(width: 3.5)
                            .clipShape(shape)
                            .allowsHitTesting(false)
                    }
                }
                .overlay(alignment: .topTrailing) {
                    shape
                        .fill(
                            LinearGradient(
                                colors: [
                                    self.palette.accentHighlight.color.opacity(0.14),
                                    Color.clear,
                                ],
                                startPoint: .topTrailing,
                                endPoint: .center
                            )
                        )
                        .allowsHitTesting(false)
                }

            // Crisp graphic outline
            shape
                .stroke(
                    self.hudOutlineColor,
                    lineWidth: self.contrast == .increased ? 2.2 : 1.75
                )
                .allowsHitTesting(false)
        }
    }
}

/// Interactive static preview card showing how the live dictation overlay renders
/// under the currently active `MiniTheme` layout, palette, position, and size settings.
struct LocalSpeechOverlayPreviewCard: View {
    let theme: MiniTheme
    let overlayPosition: SettingsStore.OverlayPosition
    let overlaySize: SettingsStore.OverlaySize
    let notchMode: SettingsStore.NotchPresentationMode
    let isThemedOverlayEnabled: Bool
    let showStreamingPreview: Bool
    let activeProfileTitle: String

    private var isDarkStyle: Bool {
        self.theme.style.preferredColorScheme == .dark
    }

    private var barColor: Color {
        self.isThemedOverlayEnabled ? self.theme.palette.accent.color : Color.white.opacity(0.85)
    }

    private var isPill: Bool {
        self.overlayPosition == .bottom && self.overlaySize == .pill
    }

    private var sampleHeights: [CGFloat] {
        self.isPill ? [6, 12, 16, 10, 14, 7] : [6, 11, 18, 13, 21, 16, 9, 15, 19, 12, 8]
    }

    var body: some View {
        let p = self.theme.palette

        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Live HUD Preview")
                    .font(self.theme.typography.sectionHeading)
                    .foregroundStyle(p.muted.color)
                Spacer()
                Text(self.overlayBadgeText)
                    .font(self.theme.typography.badge)
                    .foregroundStyle(p.accentInk.color)
                    .padding(.horizontal, 7)
                    .padding(.vertical, 2)
                    .background(
                        RoundedRectangle(cornerRadius: self.theme.layout.isExpressive ? 2 : 5)
                            .fill(p.accentSurface.color)
                    )
            }

            ZStack {
                RoundedRectangle(cornerRadius: self.theme.layout.isExpressive ? 4 : 10, style: .continuous)
                    .fill(p.canvas.color)
                    .overlay {
                        RoundedRectangle(cornerRadius: self.theme.layout.isExpressive ? 4 : 10, style: .continuous)
                            .strokeBorder(p.border.color.opacity(0.75), lineWidth: 1)
                    }

                self.previewHUD
                    .padding(.horizontal, 16)
                    .padding(.vertical, 14)
            }
            .frame(maxWidth: .infinity)
            .frame(height: self.showStreamingPreview && !self.isPill ? 96 : 68)
        }
    }

    private var overlayBadgeText: String {
        if self.overlayPosition == .top {
            return "Top · \(self.notchMode.displayName)"
        }
        return "Bottom · \(self.overlaySize.displayName)"
    }

    @ViewBuilder
    private var previewHUD: some View {
        let cornerRadius: CGFloat = self.isPill ? 16 : 12
        let content = VStack(spacing: 6) {
            if self.showStreamingPreview, !self.isPill {
                Text("Local dictation live preview in \(self.activeProfileTitle)...")
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(Color.white.opacity(0.92))
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            HStack(spacing: 10) {
                Circle()
                    .fill(self.barColor)
                    .frame(width: 7, height: 7)

                HStack(alignment: .center, spacing: 2.5) {
                    ForEach(Array(self.sampleHeights.enumerated()), id: \.offset) { _, barHeight in
                        RoundedRectangle(cornerRadius: 1.5, style: .continuous)
                            .fill(self.barColor)
                            .frame(width: 2.5, height: barHeight)
                    }
                }
                .frame(height: 22)

                if !self.isPill {
                    Spacer(minLength: 8)
                    Text(self.activeProfileTitle)
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(Color.white.opacity(0.72))
                        .lineLimit(1)
                }
            }
        }
        .padding(.horizontal, self.isPill ? 14 : 16)
        .padding(.vertical, self.isPill ? 8 : 10)
        .frame(maxWidth: self.isPill ? 140 : 320)

        if self.isThemedOverlayEnabled {
            content
                .background(
                    MiniThemedOverlayBackground(
                        layout: self.theme.layout,
                        palette: self.theme.palette,
                        isDarkStyle: self.isDarkStyle,
                        cornerRadius: cornerRadius,
                        castsShadow: true,
                        showsBorder: true,
                        isPill: self.isPill
                    )
                    .equatable()
                )
        } else {
            content
                .background(
                    RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                        .fill(Color(red: 0.05, green: 0.06, blue: 0.09))
                        .overlay {
                            RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                                .strokeBorder(Color.white.opacity(0.18), lineWidth: 1)
                        }
                        .shadow(color: Color.black.opacity(0.32), radius: 10, x: 0, y: 5)
                )
        }
    }
}
