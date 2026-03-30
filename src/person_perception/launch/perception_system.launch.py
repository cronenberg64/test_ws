"""
ROS 2 Launch File for Person Learning System (Grounded-SAM Edition)
====================================================================
Starts the 2-node perception pipeline:
  /vision_node -> /person_detection -> /person_tracker -> /tracked_person

Prompt-driven detection via:
  ros2 topic pub /vision/prompt std_msgs/msg/String "{data: 'chocolate egg, tea bag'}" --once
"""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    """Generate launch description for the PLS Demo."""

    return LaunchDescription([
        # === Node 1: Vision Node (Grounded-SAM Detection) ===
        # Subscribes: /vision/prompt (std_msgs/String)
        # Publishes:  /person_detection (std_msgs/String JSON)
        Node(
            package='person_perception',
            executable='vision_node',
            name='vision_node',
            output='screen',
            parameters=[{
                'dino_model': 'IDEA-Research/grounding-dino-tiny',
                'sam_model': 'sam2_b.pt',
                'box_threshold': 0.35,
                'text_threshold': 0.25,
                'publish_rate': 15.0,
                'show_debug_window': True,
                'use_webcam': True,
                'camera_id': 0,
                'device': '',   # auto-detect (cuda if available)
            }],
        ),

        # === Node 2: Person Tracker (Identity + Object Association) ===
        # Subscribes: /person_detection
        # Publishes:  /tracked_person (std_msgs/String JSON)
        Node(
            package='person_perception',
            executable='person_tracker',
            name='person_tracker',
            output='screen',
            parameters=[{
                'show_debug_window': True,
                'embeddings_path': '',
            }],
        ),
    ])
