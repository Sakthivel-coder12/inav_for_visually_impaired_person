import os
import cv2
import numpy as np
from ultralytics import YOLO
import base64
from io import BytesIO
from PIL import Image, ExifTags
import logging
import threading
import time
from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.camera import Camera
from kivy.uix.popup import Popup
from kivy.uix.textinput import TextInput
from kivy.uix.scrollview import ScrollView
from kivy.uix.gridlayout import GridLayout
from kivy.uix.switch import Switch
from kivy.clock import Clock
from kivy.core.audio import SoundLoader
from kivy.utils import platform
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class IndoorNavigationApp(App):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # Class blacklist - add classes you want to filter out
        self.blacklisted_classes = {
            'house', 'office building', 'building', 'skyscraper', 'tower'
        }
        
        # Detection settings
        self.confidence_threshold = 0.4
        self.detection_enabled = False
        self.audio_enabled = True
        self.continuous_detection = False
        
        # Model and detection state
        self.model = None
        self.last_detections = []
        self.detection_thread = None
        self.camera_capture = None
        
        # Audio feedback
        self.audio_queue = []
        self.last_audio_time = 0
        self.audio_cooldown = 2.0  # seconds between audio announcements
        
        # Load model
        self.load_yolo_model()
        
    def load_yolo_model(self):
        """Load the YOLO model"""
        try:
            self.model = YOLO('yolov8x-oiv7.pt')
            logger.info("YOLO model loaded successfully")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            # Fallback to default model
            try:
                self.model = YOLO('yolov8n.pt')  # Smaller, faster model for mobile
                logger.info("Using default YOLOv8n model")
            except Exception as e2:
                logger.error(f"Failed to load any model: {e2}")
                self.model = None

    def build(self):
        """Build the main UI"""
        main_layout = BoxLayout(orientation='vertical', padding=10, spacing=10)
        
        # Title
        title = Label(
            text='Indoor Navigation Assistant',
            size_hint_y=None,
            height=50,
            font_size=20,
            bold=True
        )
        main_layout.add_widget(title)
        
        # Camera preview
        self.camera = Camera(
            play=True,
            resolution=(640, 480),
            size_hint_y=0.6
        )
        main_layout.add_widget(self.camera)
        
        # Control panel
        control_panel = self.create_control_panel()
        main_layout.add_widget(control_panel)
        
        # Detection results
        self.results_label = Label(
            text='Ready to detect objects...',
            text_size=(None, None),
            halign='left',
            valign='top',
            size_hint_y=0.3
        )
        scroll = ScrollView()
        scroll.add_widget(self.results_label)
        main_layout.add_widget(scroll)
        
        # Start detection timer
        Clock.schedule_interval(self.update_detection, 1.0)
        
        return main_layout
    
    def create_control_panel(self):
        """Create the control panel with buttons and settings"""
        panel = GridLayout(cols=2, size_hint_y=None, height=200, spacing=10)
        
        # Detection toggle
        detect_btn = Button(
            text='Start Detection',
            size_hint_y=None,
            height=50
        )
        detect_btn.bind(on_press=self.toggle_detection)
        self.detect_btn = detect_btn
        panel.add_widget(detect_btn)
        
        # Single detection
        single_detect_btn = Button(
            text='Detect Once',
            size_hint_y=None,
            height=50
        )
        single_detect_btn.bind(on_press=self.detect_once)
        panel.add_widget(single_detect_btn)
        
        # Audio toggle
        audio_layout = BoxLayout(orientation='horizontal')
        audio_layout.add_widget(Label(text='Audio Feedback:'))
        audio_switch = Switch(active=self.audio_enabled)
        audio_switch.bind(active=self.toggle_audio)
        audio_layout.add_widget(audio_switch)
        panel.add_widget(audio_layout)
        
        # Settings button
        settings_btn = Button(
            text='Settings',
            size_hint_y=None,
            height=50
        )
        settings_btn.bind(on_press=self.show_settings)
        panel.add_widget(settings_btn)
        
        return panel
    
    def toggle_detection(self, button):
        """Toggle continuous detection on/off"""
        self.detection_enabled = not self.detection_enabled
        
        if self.detection_enabled:
            button.text = 'Stop Detection'
            self.continuous_detection = True
        else:
            button.text = 'Start Detection'
            self.continuous_detection = False
    
    def detect_once(self, button):
        """Perform a single detection"""
        if self.model is None:
            self.show_error("Model not loaded")
            return
            
        # Capture current camera frame
        try:
            # Get camera texture and convert to image
            if hasattr(self.camera, 'texture') and self.camera.texture:
                # Convert camera texture to numpy array
                texture = self.camera.texture
                image_data = np.frombuffer(texture.pixels, np.uint8)
                image_data = image_data.reshape(texture.height, texture.width, 4)
                
                # Convert RGBA to RGB
                image_rgb = cv2.cvtColor(image_data, cv2.COLOR_RGBA2RGB)
                
                # Process the image
                self.process_image(image_rgb)
            else:
                self.show_error("Camera not ready")
                
        except Exception as e:
            logger.error(f"Detection error: {e}")
            self.show_error(f"Detection failed: {str(e)}")
    
    def update_detection(self, dt):
        """Continuous detection update"""
        if self.continuous_detection and self.detection_enabled:
            self.detect_once(None)
    
    def process_image(self, image_rgb):
        """Process image with YOLO detection"""
        if self.model is None:
            return
            
        try:
            # Convert RGB to BGR for YOLO
            image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
            
            # Run detection
            results = self.model(image_bgr, verbose=False, conf=self.confidence_threshold)
            
            # Process results
            detections = []
            filtered_count = 0
            
            for r in results:
                boxes = r.boxes
                if boxes is not None:
                    for box in boxes:
                        class_name = self.model.names[int(box.cls[0])]
                        
                        # Skip blacklisted classes
                        if self.is_class_blacklisted(class_name):
                            filtered_count += 1
                            continue
                        
                        bbox_coords = box.xyxy[0].tolist()
                        confidence = float(box.conf[0])
                        
                        detection = {
                            'class_name': class_name,
                            'confidence': confidence,
                            'bbox': bbox_coords,
                            'class_id': int(box.cls[0])
                        }
                        detections.append(detection)
            
            self.last_detections = detections
            
            # Update UI
            self.update_results_display(detections, filtered_count)
            
            # Audio feedback
            if self.audio_enabled and detections:
                self.provide_audio_feedback(detections)
                
        except Exception as e:
            logger.error(f"Processing error: {e}")
            self.show_error(f"Processing failed: {str(e)}")
    
    def is_class_blacklisted(self, class_name):
        """Check if a class is blacklisted"""
        return class_name.lower() in self.blacklisted_classes
    
    def update_results_display(self, detections, filtered_count):
        """Update the results display"""
        if not detections:
            text = "No objects detected"
        else:
            text = f"Detected {len(detections)} objects:\n\n"
            
            # Sort by distance (closer objects have larger bounding boxes)
            sorted_detections = sorted(detections, 
                                     key=lambda x: self.calculate_object_size(x['bbox']), 
                                     reverse=True)
            
            for i, det in enumerate(sorted_detections):
                distance = self.estimate_distance(det['bbox'])
                direction = self.estimate_direction(det['bbox'])
                
                text += f"{i+1}. {det['class_name'].title()}\n"
                text += f"   Confidence: {det['confidence']:.2f}\n"
                text += f"   Distance: {distance}\n"
                text += f"   Direction: {direction}\n\n"
        
        if filtered_count > 0:
            text += f"\n(Filtered {filtered_count} irrelevant objects)"
        
        self.results_label.text = text
        self.results_label.text_size = (self.results_label.width, None)
    
    def calculate_object_size(self, bbox):
        """Calculate object size from bounding box"""
        x1, y1, x2, y2 = bbox
        return (x2 - x1) * (y2 - y1)
    
    def estimate_distance(self, bbox):
        """Estimate relative distance based on bounding box size"""
        size = self.calculate_object_size(bbox)
        
        if size > 50000:
            return "Very Close"
        elif size > 20000:
            return "Close"
        elif size > 8000:
            return "Medium"
        elif size > 3000:
            return "Far"
        else:
            return "Very Far"
    
    def estimate_direction(self, bbox):
        """Estimate direction based on bounding box center"""
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        
        # Assuming camera width of 640
        camera_width = 640
        
        if center_x < camera_width * 0.3:
            return "Left"
        elif center_x > camera_width * 0.7:
            return "Right"
        else:
            return "Center"
    
    def provide_audio_feedback(self, detections):
        """Provide audio feedback for detections"""
        current_time = time.time()
        
        # Respect audio cooldown
        if current_time - self.last_audio_time < self.audio_cooldown:
            return
        
        if not detections:
            return
        
        # Get the closest object
        closest = max(detections, key=lambda x: self.calculate_object_size(x['bbox']))
        
        # Create audio message
        distance = self.estimate_distance(closest['bbox'])
        direction = self.estimate_direction(closest['bbox'])
        
        message = f"{closest['class_name']} {distance.lower()} {direction.lower()}"
        
        # For now, just update a label (you can integrate TTS here)
        self.announce_text(message)
        self.last_audio_time = current_time
    
    def announce_text(self, text):
        """Announce text (placeholder for TTS integration)"""
        # This is where you would integrate text-to-speech
        # For now, we'll just log it
        logger.info(f"Audio: {text}")
        
        # You can integrate pyttsx3 or similar TTS library here
        # Example:
        # import pyttsx3
        # engine = pyttsx3.init()
        # engine.say(text)
        # engine.runAndWait()
    
    def toggle_audio(self, switch, value):
        """Toggle audio feedback"""
        self.audio_enabled = value
    
    def show_settings(self, button):
        """Show settings popup"""
        content = BoxLayout(orientation='vertical', spacing=10, padding=10)
        
        # Confidence threshold
        conf_layout = BoxLayout(orientation='horizontal')
        conf_layout.add_widget(Label(text='Confidence Threshold:'))
        conf_input = TextInput(
            text=str(self.confidence_threshold),
            multiline=False,
            size_hint_x=0.3
        )
        conf_layout.add_widget(conf_input)
        content.add_widget(conf_layout)
        
        # Blacklist management
        content.add_widget(Label(text='Blacklisted Classes:', size_hint_y=None, height=30))
        
        blacklist_text = ', '.join(self.blacklisted_classes)
        blacklist_input = TextInput(
            text=blacklist_text,
            multiline=True,
            size_hint_y=0.5
        )
        content.add_widget(blacklist_input)
        
        # Buttons
        button_layout = BoxLayout(orientation='horizontal', size_hint_y=None, height=50)
        
        save_btn = Button(text='Save')
        cancel_btn = Button(text='Cancel')
        
        popup = Popup(
            title='Settings',
            content=content,
            size_hint=(0.8, 0.8)
        )
        
        def save_settings(btn):
            try:
                # Update confidence threshold
                self.confidence_threshold = float(conf_input.text)
                
                # Update blacklist
                blacklist_items = [item.strip().lower() for item in blacklist_input.text.split(',')]
                self.blacklisted_classes = set(filter(None, blacklist_items))
                
                popup.dismiss()
            except ValueError:
                self.show_error("Invalid confidence threshold value")
        
        def cancel_settings(btn):
            popup.dismiss()
        
        save_btn.bind(on_press=save_settings)
        cancel_btn.bind(on_press=cancel_settings)
        
        button_layout.add_widget(save_btn)
        button_layout.add_widget(cancel_btn)
        content.add_widget(button_layout)
        
        popup.open()
    
    def show_error(self, message):
        """Show error popup"""
        popup = Popup(
            title='Error',
            content=Label(text=message),
            size_hint=(0.7, 0.3)
        )
        popup.open()
    
    def on_stop(self):
        """Cleanup when app stops"""
        self.detection_enabled = False
        self.continuous_detection = False
        
        if self.camera:
            self.camera.play = False


class NavigationApp(IndoorNavigationApp):
    pass


if __name__ == '__main__':
    NavigationApp().run()