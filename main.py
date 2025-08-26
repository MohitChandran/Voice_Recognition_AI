"""
Voice-Activated Assistant with Speaker Verification and User Management
=====================================================================

Required pip packages:
pip install streamlit sounddevice webrtcvad speechbrain torch torchaudio openai-whisper groq numpy scipy librosa

Setup Instructions:
1. Install the required packages above
2. Set your Groq API key in the GROQ_API_KEY variable below
3. Run with: streamlit run app.py
4. On first launch, enter a username and click "Enroll New User" to record your voiceprint
5. After enrollment, use "Start Recording" to interact with the assistant

Note: This application requires microphone access and may take time to load models on first run.

For Windows users experiencing torchaudio backend issues:
- Install ffmpeg: https://ffmpeg.org/download.html
- Or use conda: conda install ffmpeg

IMPORTANT: This application works best when run locally. 
Cloud deployment may have audio device limitations.
"""

import streamlit as st
import sounddevice as sd
import numpy as np
import webrtcvad
import whisper
import torch
import pickle
import os
import tempfile
import threading
import time
import json
from groq import Groq
from scipy.spatial.distance import cosine
import io
import warnings
from datetime import datetime
import queue

# Suppress deprecation warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Try different audio backends for torchaudio compatibility
try:
    import torchaudio
    if os.name == 'nt':  # Windows
        try:
            torchaudio.set_audio_backend("soundfile")
        except:
            pass
except ImportError:
    torchaudio = None

# Import SpeechBrain with error handling
try:
    from speechbrain.inference import SpeakerRecognition
except ImportError:
    try:
        from speechbrain.pretrained import SpeakerRecognition
    except ImportError:
        SpeakerRecognition = None

# Configuration
GROQ_API_KEY = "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"  # Replace with your actual Groq API key
GROQ_MODEL = "llama3-8b-8192"
SAMPLE_RATE = 16000
FRAME_DURATION_MS = 30  
FRAME_SIZE = int(SAMPLE_RATE * FRAME_DURATION_MS / 1000)
SIMILARITY_THRESHOLD = 0.35 
USERS_DATA_FILE = "enrolled_users.json"
VOICEPRINTS_DIR = "voiceprints"
ENROLLMENT_DURATION = 10  
MIN_SPEECH_DURATION = 1.0  

# Create voiceprints directory if it doesn't exist
os.makedirs(VOICEPRINTS_DIR, exist_ok=True)

def l2norm(x):
    """L2-normalize a vector so its length = 1."""
    import numpy as np
    n = np.linalg.norm(x) + 1e-9   # epsilon avoids divide-by-zero
    return x / n


def check_audio_devices():
    """Check if audio devices are available"""
    try:
        devices = sd.query_devices()
        input_devices = [d for d in devices if d['max_input_channels'] > 0]
        return len(input_devices) > 0, input_devices
    except Exception as e:
        return False, str(e)

def test_audio_recording():
    """Test basic audio recording functionality"""
    try:
        # Try to record 1 second of audio
        test_audio = sd.rec(int(1 * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype=np.float32)
        sd.wait()
        return True, "Audio recording test successful"
    except Exception as e:
        return False, f"Audio recording test failed: {str(e)}"

class VoiceAssistant:
    def __init__(self):
        self.vad = None
        self.whisper_model = None
        self.speaker_model = None
        self.groq_client = None
        self.users_data = {}
        self.is_recording = False
        self.audio_queue = queue.Queue()
        
        # Initialize VAD with error handling
        try:
            self.vad = webrtcvad.Vad(2)
        except Exception as e:
            st.error(f"Failed to initialize Voice Activity Detector: {e}")
        
        # Initialize session state
        if 'initialized' not in st.session_state:
            st.session_state.initialized = False
            st.session_state.status = "Initializing..."
            st.session_state.transcript = ""
            st.session_state.response = ""
            st.session_state.enrolled_users = {}
            st.session_state.current_user = None
            st.session_state.enrollment_progress = 0
            st.session_state.show_recording_interface = False
            st.session_state.audio_devices_available = False
    
    @st.cache_resource
    def load_models(_self):
        """Load all required models with caching"""
        try:
            models_loaded = {"whisper": None, "speaker": None, "groq": None}
            
            # Load Whisper model
            try:
                models_loaded["whisper"] = whisper.load_model("base")
                st.success("✅ Whisper model loaded successfully")
            except Exception as e:
                st.error(f"❌ Failed to load Whisper model: {e}")
                return None, None, None
            
            # Load SpeechBrain speaker verification model
            if SpeakerRecognition is None:
                st.warning("⚠️ SpeechBrain not available. Speaker verification will be disabled.")
                models_loaded["speaker"] = None
            else:
                try:
                    savedir = os.path.join(os.path.expanduser("~"), ".speechbrain_models", "spkrec-ecapa-voxceleb")
                    models_loaded["speaker"] = SpeakerRecognition.from_hparams(
                        source="speechbrain/spkrec-ecapa-voxceleb",
                        savedir=savedir
                    )
                    st.success("✅ Speaker recognition model loaded successfully")
                except Exception as e:
                    st.warning(f"⚠️ Speaker recognition model failed to load: {e}")
                    models_loaded["speaker"] = None
            
            # Initialize Groq client
            try:
                models_loaded["groq"] = Groq(api_key=GROQ_API_KEY)
                st.success("✅ Groq client initialized successfully")
            except Exception as e:
                st.warning(f"⚠️ Groq client initialization failed: {e}")
                models_loaded["groq"] = None
            
            return models_loaded["whisper"], models_loaded["speaker"], models_loaded["groq"]
            
        except Exception as e:
            st.error(f"❌ Error loading models: {str(e)}")
            return None, None, None
    
    def initialize_models(self):
        """Initialize models and check audio devices"""
        if not st.session_state.initialized:
            # Check audio devices first
            devices_available, device_info = check_audio_devices()
            st.session_state.audio_devices_available = devices_available
            
            if not devices_available:
                st.error("🎤 No audio input devices detected!")
                st.error(f"Device info: {device_info}")
                st.stop()
            else:
                st.success(f"🎤 Audio devices available: {len(device_info) if isinstance(device_info, list) else 'Unknown'}")
            
            # Test audio recording
            recording_works, test_message = test_audio_recording()
            if not recording_works:
                st.error(f"🔴 Audio recording test failed: {test_message}")
                st.stop()
            else:
                st.success(f"🟢 Audio recording test: {test_message}")
            
            with st.spinner("Loading AI models (this may take a few minutes)..."):
                self.whisper_model, self.speaker_model, self.groq_client = self.load_models()
                
                if self.whisper_model:
                    st.session_state.initialized = True
                    st.session_state.status = "Ready"
                    self.load_users_data()
                else:
                    st.session_state.status = "Failed to initialize models"
        else:
            self.whisper_model, self.speaker_model, self.groq_client = self.load_models()
            if self.speaker_model:
                self.load_users_data()
    
    def load_users_data(self):
        """Load users data from JSON file"""
        if os.path.exists(USERS_DATA_FILE):
            try:
                with open(USERS_DATA_FILE, 'r') as f:
                    self.users_data = json.load(f)
                st.session_state.enrolled_users = self.users_data
                st.session_state.show_recording_interface = len(self.users_data) > 0
            except Exception as e:
                st.error(f"Error loading users data: {str(e)}")
                self.users_data = {}
                st.session_state.enrolled_users = {}
    
    def save_users_data(self):
        """Save users data to JSON file"""
        try:
            with open(USERS_DATA_FILE, 'w') as f:
                json.dump(self.users_data, f, indent=2)
            st.session_state.enrolled_users = self.users_data
        except Exception as e:
            st.error(f"Error saving users data: {str(e)}")
    
    def get_user_voiceprint_path(self, username):
        """Get the file path for a user's voiceprint"""
        return os.path.join(VOICEPRINTS_DIR, f"{username.lower().replace(' ', '_')}_voiceprint.pkl")
    
    def audio_to_embedding(self, audio_data):
        """Convert audio data to speaker embedding"""
        if self.speaker_model is None:
            return None
            
        try:
            # Convert to torch tensor
            if isinstance(audio_data, np.ndarray):
                audio_tensor = torch.tensor(audio_data, dtype=torch.float32)
            else:
                audio_tensor = audio_data
            
            # Ensure correct shape (1D)
            if audio_tensor.dim() > 1:
                audio_tensor = audio_tensor.squeeze()
            
            # Get speaker embedding
            embedding = self.speaker_model.encode_batch(audio_tensor.unsqueeze(0))
            emb= embedding.squeeze().numpy()
            emb = l2norm(emb)
            return emb
        except Exception as e:
            st.error(f"Error creating embedding: {str(e)}")
            return None
    
    def verify_speaker(self, audio_data):
        """Verify if the speaker matches any enrolled user"""
        if self.speaker_model is None:
            return "Unknown User" if len(self.users_data) > 0 else None
            
        if len(self.users_data) == 0:
            return None
        
        current_embedding = self.audio_to_embedding(audio_data)
        current_embedding = l2norm(current_embedding)
        if current_embedding is None:
            return None
        
        best_match = None
        best_distance = float('inf')
        
        # Check against all enrolled users
        for username, user_info in self.users_data.items():
            voiceprint_path = self.get_user_voiceprint_path(username)
            if os.path.exists(voiceprint_path):
                try:
                    with open(voiceprint_path, 'rb') as f:
                        enrolled_embedding = pickle.load(f)
                    
                    distance = cosine(l2norm(enrolled_embedding), current_embedding)
                    st.write(f"[DEBUG] {username} distance = {distance:.3f}")
                    if distance < SIMILARITY_THRESHOLD and distance < best_distance:
                        best_distance = distance
                        best_match = username
                except Exception as e:
                    st.error(f"Error loading voiceprint for {username}: {str(e)}")
        
        return best_match
    
    def transcribe_audio(self, audio_data):
        """Transcribe audio using Whisper"""
        try:
            # Normalize audio
            audio_normalized = audio_data.astype(np.float32)
            if np.max(np.abs(audio_normalized)) > 0:
                audio_normalized = audio_normalized / np.max(np.abs(audio_normalized))
            
            # Transcribe directly with numpy array
            result = self.whisper_model.transcribe(audio_normalized)
            return result['text'].strip()
            
        except Exception as e:
            st.error(f"Transcription error: {str(e)}")
            return ""
    
    def get_llm_response(self, text, username):
        """Get response from Groq LLM or simulate response"""
        if not self.groq_client:
            # Simulate response if Groq is not available
            return f"Hello {username}! I heard you say: '{text}'. This is a simulated response since Groq API is not configured."
        
        try:
            response = self.groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": f"You are a helpful voice assistant speaking to {username}. Provide concise, helpful responses."},
                    {"role": "user", "content": text}
                ],
                max_tokens=150,
                temperature=0.7
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error getting LLM response: {str(e)}"
    
    def is_speech(self, audio_frame):
        """Check if audio frame contains speech using WebRTC VAD"""
        if self.vad is None:
            return True  # Fallback: assume all audio is speech
            
        try:
            # Convert to 16-bit PCM
            pcm_data = (audio_frame * 32767).astype(np.int16).tobytes()
            return self.vad.is_speech(pcm_data, SAMPLE_RATE)
        except:
            return True  # Fallback: assume speech if VAD fails
    
    def enroll_new_user(self, username, duration=ENROLLMENT_DURATION):
        """Enroll a new user with voice recording"""
        if not username.strip():
            return False, "Please enter a valid username"
        
        username = username.strip()
        if username.lower() in [u.lower() for u in self.users_data.keys()]:
            return False, "Username already exists"
        
        st.session_state.status = f"Recording voice for {username}..."
        
        try:
            # Show recording instructions
            recording_placeholder = st.empty()
            progress_placeholder = st.empty()
            
            with recording_placeholder.container():
                st.info(f"🎤 Recording voice sample for **{username}**")
                st.write("Please speak clearly for the next 5 seconds...")
            
            # Record audio
            audio_data = sd.rec(int(duration * SAMPLE_RATE), 
                              samplerate=SAMPLE_RATE, 
                              channels=1, 
                              dtype=np.float32)
            
            # Show progress
            progress_bar = progress_placeholder.progress(0)
            for i in range(duration):
                time.sleep(1)
                progress = (i + 1) / duration
                progress_bar.progress(progress)
                st.session_state.enrollment_progress = progress
            
            sd.wait()  # Wait for recording to complete
            
            # Clear placeholders
            recording_placeholder.empty()
            progress_placeholder.empty()
            
            # Create embedding if speaker model is available
            if self.speaker_model:
                audio_flat = audio_data.flatten()
                embedding = self.audio_to_embedding(audio_flat)
                embedding = l2norm(embedding)
                if embedding is not None:
                    # Save voiceprint
                    voiceprint_path = self.get_user_voiceprint_path(username)
                    with open(voiceprint_path, 'wb') as f:
                        pickle.dump(embedding, f)
                else:
                    return False, "Could not create voice profile"
            
            # Update users data
            self.users_data[username] = {
                'enrolled_date': datetime.now().isoformat(),
                'voiceprint_file': self.get_user_voiceprint_path(username) if self.speaker_model else None
            }
            self.save_users_data()
            
            st.session_state.status = f"User {username} enrolled successfully!"
            st.session_state.show_recording_interface = True
            return True, f"User {username} enrolled successfully!"
                
        except Exception as e:
            st.session_state.status = f"Enrollment error: {str(e)}"
            return False, f"Enrollment error: {str(e)}"
    
    def delete_user(self, username):
        """Delete a user's enrollment"""
        if username in self.users_data:
            # Delete voiceprint file
            voiceprint_path = self.get_user_voiceprint_path(username)
            if os.path.exists(voiceprint_path):
                os.remove(voiceprint_path)
            
            # Remove from users data
            del self.users_data[username]
            self.save_users_data()
            
            # Hide recording interface if no users left
            if len(self.users_data) == 0:
                st.session_state.show_recording_interface = False
            
            return True
        return False
    
    def record_and_process_audio(self, duration=5):
        """Simple recording function for testing"""
        try:
            st.info(f"🎤 Recording for {duration} seconds...")
            
            # Record audio
            audio_data = sd.rec(int(duration * SAMPLE_RATE), 
                              samplerate=SAMPLE_RATE, 
                              channels=1, 
                              dtype=np.float32)
            
            # Show progress
            progress_bar = st.progress(0)
            for i in range(duration):
                time.sleep(1)
                progress_bar.progress((i + 1) / duration)
            
            sd.wait()
            progress_bar.empty()
            
            # Process audio
            audio_flat = audio_data.flatten()
            
            # Verify speaker
            recognized_user = self.verify_speaker(audio_flat)
            
            if recognized_user:
                # Transcribe
                transcript = self.transcribe_audio(audio_flat)
                
                if transcript:
                    # Get response
                    response = self.get_llm_response(transcript, recognized_user)
                    
                    # Update session state
                    st.session_state.current_user = recognized_user
                    st.session_state.transcript = transcript
                    st.session_state.response = response
                    st.session_state.status = f"Response ready for {recognized_user}"
                else:
                    st.session_state.transcript = ""
                    st.session_state.response = "No speech detected"
                    st.session_state.status = "No speech detected"
            else:
                st.session_state.current_user = None
                st.session_state.transcript = ""
                st.session_state.response = "User not recognized"
                st.session_state.status = "User not recognized"
            
            return True
            
        except Exception as e:
            st.error(f"Recording error: {str(e)}")
            st.session_state.status = f"Recording error: {str(e)}"
            return False

def main():
    st.set_page_config(page_title="Voice Assistant with Speaker Verification", 
                      page_icon="🎙️", 
                      layout="wide")
    
    st.title("🎙️ Voice Assistant with Speaker Verification")
    st.markdown("*Secure voice assistant that only responds to enrolled users*")
    
    # Initialize assistant
    if 'assistant' not in st.session_state:
        st.session_state.assistant = VoiceAssistant()
    
    assistant = st.session_state.assistant
    
    # Initialize models and check audio
    assistant.initialize_models()
    
    if not st.session_state.initialized:
        st.warning("⏳ System is still initializing. Please wait...")
        st.stop()
    
    # Audio device status
    if st.session_state.audio_devices_available:
        st.success("🎤 Audio devices ready")
    else:
        st.error("🚫 Audio devices not available")
        st.stop()
    
    # Sidebar for user management
    with st.sidebar:
        st.header("👥 User Management")
        
        # Display enrolled users
        if st.session_state.enrolled_users:
            st.subheader("Enrolled Users:")
            for username, user_info in st.session_state.enrolled_users.items():
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.text(f"👤 {username}")
                    enrolled_date = user_info.get('enrolled_date', 'Unknown')[:10]
                    st.caption(f"Enrolled: {enrolled_date}")
                with col2:
                    if st.button("🗑️", key=f"delete_{username}", help=f"Delete {username}"):
                        if assistant.delete_user(username):
                            st.success(f"User {username} deleted!")
                            st.rerun()
                        else:
                            st.error("Failed to delete user")
        else:
            st.info("No users enrolled yet")
        
        st.markdown("---")
        
        # Enroll new user section
        st.subheader("🆕 Enroll New User")
        new_username = st.text_input("Enter Username:", placeholder="e.g., John Doe")
        
        if st.button("🎤 Enroll New User", type="primary", disabled=not new_username.strip()):
            success, message = assistant.enroll_new_user(new_username)
            if success:
                st.success(message)
                st.rerun()
            else:
                st.error(message)
    
    # Main interface
    if not st.session_state.show_recording_interface:
        # Show enrollment prompt
        st.info("👋 Welcome! Please enroll at least one user to start using the voice assistant.")
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown("### Getting Started")
            st.markdown("""
            1. **Enter your name** in the sidebar
            2. **Click "Enroll New User"** and speak clearly for 5 seconds
            3. **Start using the voice assistant** after enrollment!
            """)
    else:
        # Recording interface
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            st.markdown("### 🎤 Voice Commands")
            
            # Simple recording button
            if st.button("🎤 Record Voice Command (5 seconds)", 
                        type="primary", 
                        use_container_width=True):
                assistant.record_and_process_audio(5)
                st.rerun()
    
    # Status display
    st.markdown("---")
    status_colors = {
        "Ready": "🟢",
        "Recording": "🔵", 
        "Processing": "🟡",
        "Response ready": "🟢",
        "User not recognized": "🔴",
        "No speech detected": "🟡"
    }
    
    status_key = next((k for k in status_colors.keys() if k in st.session_state.status), "⚪")
    st.markdown(f"**Status:** {status_colors.get(status_key, '⚪')} {st.session_state.status}")
    
    # Results display
    if st.session_state.response == "User not recognized":
        st.error("🚫 **User not recognized** - Voice verification failed")
    elif st.session_state.transcript or st.session_state.response:
        if st.session_state.current_user:
            st.success(f"👤 **Recognized User:** {st.session_state.current_user}")
        
        if st.session_state.transcript:
            st.markdown("### 🔤 Transcript")
            st.info(st.session_state.transcript)
        
        if st.session_state.response and st.session_state.response not in ["User not recognized", "No speech detected"]:
            st.markdown("### 🤖 Assistant Response")
            st.success(st.session_state.response)
    
    # Instructions and troubleshooting
    with st.expander("📋 Instructions & Troubleshooting"):
        st.markdown("""
        ### How to Use the Voice Assistant
        
        **First Time Setup:**
        1. Enter your name in the sidebar under "Enroll New User"
        2. Click "🎤 Enroll New User" and speak clearly for 5 seconds
        3. Wait for confirmation that enrollment was successful
        
        **Using the Assistant:**
        1. Click "🎤 Record Voice Command" to record for 5 seconds
        2. Speak your command clearly
        3. Wait for the transcript and response
        
        **Troubleshooting:**
        - **No audio devices**: Check microphone permissions and hardware
        - **Recording fails**: Try restarting the application
        - **Models not loading**: Check internet connection for initial download
        - **Groq API errors**: Verify your API key is correctly set
        
        **Tips:**
        - Speak clearly and avoid background noise
        - Ensure microphone permissions are enabled
        - Use a good quality microphone for best results
        """)

if __name__ == "__main__":
    main()