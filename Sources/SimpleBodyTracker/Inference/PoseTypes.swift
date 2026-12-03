import CoreGraphics
import Foundation

/// A single body keypoint in normalized frame coordinates (0...1, origin top-left).
struct Keypoint: Sendable {
    var point: CGPoint
    var confidence: Float
}

/// One detected person.
struct PoseDetection: Sendable, Identifiable {
    let id: Int
    /// Bounding box in normalized frame coordinates (0...1, origin top-left).
    let box: CGRect
    let score: Float
    let keypoints: [Keypoint]
}

/// The result of running the pose model on one camera frame.
struct PoseFrameResult: Sendable {
    let detections: [PoseDetection]
    /// Size, in pixels, of the camera frame the detections refer to.
    let frameSize: CGSize
    /// Seconds spent in pre-processing + inference + post-processing, or nil if no model ran.
    let inferenceTime: TimeInterval?
    /// Host time (seconds) when the frame was processed.
    let timestamp: TimeInterval
}

/// The 17-keypoint COCO body layout used by Ultralytics YOLO pose models.
enum COCOPose {
    static let keypointNames = [
        "nose", "left_eye", "right_eye", "left_ear", "right_ear",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle",
    ]

    enum LimbGroup: Sendable {
        case face, torso, leftArm, rightArm, leftLeg, rightLeg
    }

    struct Limb: Sendable {
        let from: Int
        let to: Int
        let group: LimbGroup
    }

    /// Skeleton connections (same topology Ultralytics draws).
    static let limbs: [Limb] = [
        Limb(from: 15, to: 13, group: .leftLeg),
        Limb(from: 13, to: 11, group: .leftLeg),
        Limb(from: 16, to: 14, group: .rightLeg),
        Limb(from: 14, to: 12, group: .rightLeg),
        Limb(from: 11, to: 12, group: .torso),
        Limb(from: 5, to: 11, group: .torso),
        Limb(from: 6, to: 12, group: .torso),
        Limb(from: 5, to: 6, group: .torso),
        Limb(from: 5, to: 7, group: .leftArm),
        Limb(from: 6, to: 8, group: .rightArm),
        Limb(from: 7, to: 9, group: .leftArm),
        Limb(from: 8, to: 10, group: .rightArm),
        Limb(from: 1, to: 2, group: .face),
        Limb(from: 0, to: 1, group: .face),
        Limb(from: 0, to: 2, group: .face),
        Limb(from: 1, to: 3, group: .face),
        Limb(from: 2, to: 4, group: .face),
        Limb(from: 3, to: 5, group: .face),
        Limb(from: 4, to: 6, group: .face),
    ]

    static func group(forKeypoint index: Int) -> LimbGroup {
        switch index {
        case 0...4: return .face
        case 5, 7, 9: return .leftArm
        case 6, 8, 10: return .rightArm
        case 11, 13, 15: return .leftLeg
        case 12, 14, 16: return .rightLeg
        default: return .torso
        }
    }
}
