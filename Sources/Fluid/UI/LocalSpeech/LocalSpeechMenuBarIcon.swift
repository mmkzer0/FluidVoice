import AppKit

/// Minimal 5-bar monochrome waveform template icon for the macOS menu bar.
enum LocalSpeechMenuBarIcon {
    static func waveformTemplateImage() -> NSImage {
        let size = NSSize(width: 18, height: 18)
        let image = NSImage(size: size, flipped: false) { _ in
            NSColor.black.setFill()
            // Five symmetrical rounded vertical bars centered in an 18x18 template canvas.
            let barWidth: CGFloat = 1.8
            let spacing: CGFloat = 1.5
            let heights: [CGFloat] = [5.0, 9.5, 13.5, 9.5, 5.0]
            let totalWidth = CGFloat(heights.count) * barWidth + CGFloat(heights.count - 1) * spacing
            let startX = (size.width - totalWidth) / 2.0

            for (index, height) in heights.enumerated() {
                let x = startX + CGFloat(index) * (barWidth + spacing)
                let y = (size.height - height) / 2.0
                let rect = NSRect(x: x, y: y, width: barWidth, height: height)
                let radius = barWidth / 2.0
                NSBezierPath(roundedRect: rect, xRadius: radius, yRadius: radius).fill()
            }
            return true
        }
        image.isTemplate = true
        image.accessibilityDescription = "Local Speech"
        return image
    }
}
