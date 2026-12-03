import AVFoundation
import SwiftUI

/// Draws boxes, skeletons and keypoints over the aspect-fit video.
struct PoseOverlayView: View {
    let result: PoseFrameResult?
    let mirrored: Bool
    let keypointThreshold: Float
    let showBoxes: Bool
    let showSkeleton: Bool
    let showKeypoints: Bool
    let showLabels: Bool

    static let personColors: [Color] = [
        Color(red: 1.00, green: 0.22, blue: 0.22),
        Color(red: 0.20, green: 0.60, blue: 1.00),
        Color(red: 1.00, green: 0.70, blue: 0.10),
        Color(red: 0.70, green: 0.35, blue: 1.00),
        Color(red: 0.10, green: 0.85, blue: 0.55),
        Color(red: 1.00, green: 0.40, blue: 0.75),
    ]

    static func color(for group: COCOPose.LimbGroup) -> Color {
        switch group {
        case .face: return Color(red: 0.55, green: 0.85, blue: 1.0)
        case .torso: return Color(red: 1.0, green: 0.85, blue: 0.25)
        case .leftArm: return Color(red: 0.25, green: 0.95, blue: 0.45)
        case .rightArm: return Color(red: 0.10, green: 0.70, blue: 1.0)
        case .leftLeg: return Color(red: 1.0, green: 0.55, blue: 0.15)
        case .rightLeg: return Color(red: 1.0, green: 0.30, blue: 0.55)
        }
    }

    var body: some View {
        Canvas { context, size in
            guard let result, result.frameSize.width > 0, result.frameSize.height > 0 else { return }
            let videoRect = AVMakeRect(aspectRatio: result.frameSize, insideRect: CGRect(origin: .zero, size: size))
            let lineWidth = max(2, videoRect.width / 450)
            let pointRadius = max(3, videoRect.width / 300)

            func map(_ p: CGPoint) -> CGPoint {
                let x = mirrored ? 1 - p.x : p.x
                return CGPoint(x: videoRect.minX + x * videoRect.width, y: videoRect.minY + p.y * videoRect.height)
            }

            for (index, detection) in result.detections.enumerated() {
                let personColor = Self.personColors[index % Self.personColors.count]
                let topLeft = map(CGPoint(x: mirrored ? detection.box.maxX : detection.box.minX, y: detection.box.minY))
                let boxRect = CGRect(
                    x: topLeft.x, y: topLeft.y,
                    width: detection.box.width * videoRect.width,
                    height: detection.box.height * videoRect.height
                )

                if showBoxes {
                    context.stroke(
                        Path(roundedRect: boxRect, cornerRadius: 4),
                        with: .color(personColor),
                        lineWidth: lineWidth
                    )
                }

                let keypoints = detection.keypoints
                if showSkeleton, keypoints.count == COCOPose.keypointNames.count {
                    for limb in COCOPose.limbs {
                        let a = keypoints[limb.from], b = keypoints[limb.to]
                        guard a.confidence >= keypointThreshold, b.confidence >= keypointThreshold else { continue }
                        var path = Path()
                        path.move(to: map(a.point))
                        path.addLine(to: map(b.point))
                        context.stroke(
                            path,
                            with: .color(Self.color(for: limb.group)),
                            style: StrokeStyle(lineWidth: lineWidth * 1.5, lineCap: .round)
                        )
                    }
                }

                if showKeypoints {
                    for (k, keypoint) in keypoints.enumerated() where keypoint.confidence >= keypointThreshold {
                        let center = map(keypoint.point)
                        let circle = Path(ellipseIn: CGRect(
                            x: center.x - pointRadius, y: center.y - pointRadius,
                            width: pointRadius * 2, height: pointRadius * 2
                        ))
                        let fill = keypoints.count == COCOPose.keypointNames.count
                            ? Self.color(for: COCOPose.group(forKeypoint: k))
                            : personColor
                        context.fill(circle, with: .color(fill))
                        context.stroke(circle, with: .color(.black.opacity(0.6)), lineWidth: 1)
                    }
                }

                if showLabels {
                    let label = context.resolve(
                        Text("person \(detection.score, format: .number.precision(.fractionLength(2)))")
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(.white)
                    )
                    let textSize = label.measure(in: size)
                    let origin = CGPoint(x: boxRect.minX, y: max(videoRect.minY, boxRect.minY - textSize.height - 4))
                    let background = CGRect(x: origin.x, y: origin.y, width: textSize.width + 8, height: textSize.height + 4)
                    context.fill(Path(roundedRect: background, cornerRadius: 3), with: .color(personColor))
                    context.draw(label, at: CGPoint(x: origin.x + 4, y: origin.y + 2), anchor: .topLeading)
                }
            }
        }
        .allowsHitTesting(false)
    }
}
