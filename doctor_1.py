import os
import json
import time
import threading
import queue
import numpy as np
import speech_recognition as sr
import pyttsx3
import pygame
from datetime import datetime
import wave
import pyaudio
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
from collections import Counter, deque
import re
import csv
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertForSequenceClassification
from openai import OpenAI
import joblib

# ============================================
# BASE DOCTOR ASSISTANT CLASS
# ============================================

class DoctorAssistant:
    """Base Doctor Assistant class"""
    
    def __init__(self, api_key: str = None, model_type: str = 'basic'):
        self.api_key = api_key
        self.model_type = model_type
        self.conversation_history = []
        self.current_patient = {}
        self.data_collector = MedicalDataCollector()
        
        # Initialize speech recognition
        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = 300
        self.recognizer.dynamic_energy_threshold = True
        self.recognizer.pause_threshold = 0.8
        
        # Initialize text-to-speech
        self.tts_engine = pyttsx3.init()
        voices = self.tts_engine.getProperty('voices')
        if voices:
            self.tts_engine.setProperty('voice', voices[0].id)
        self.tts_engine.setProperty('rate', 150)
        
        # Audio recording settings
        self.audio_format = pyaudio.paInt16
        self.channels = 1
        self.rate = 16000
        self.chunk = 1024
        self.is_recording = False
        self.audio_frames = []
        
        # Medical knowledge base
        self.medical_knowledge = {
            'common_symptoms': {
                'fever': ['influenza', 'common cold', 'covid-19', 'pneumonia'],
                'headache': ['migraine', 'tension headache', 'sinusitis', 'hypertension'],
                'cough': ['bronchitis', 'asthma', 'pneumonia', 'common cold'],
                'fatigue': ['anemia', 'hypothyroidism', 'depression', 'chronic fatigue'],
                'nausea': ['gastroenteritis', 'migraine', 'pregnancy', 'food poisoning']
            },
            'symptom_severity': {
                'low': ['mild headache', 'occasional cough', 'slight fatigue'],
                'medium': ['persistent fever', 'moderate pain', 'frequent cough'],
                'high': ['severe chest pain', 'difficulty breathing', 'high fever', 'loss of consciousness']
            }
        }
    
    def listen(self, timeout: int = 5, phrase_time_limit: int = 15) -> Optional[str]:
        """Listen for patient speech input"""
        try:
            with sr.Microphone() as source:
                print("Listening... (speak now)")
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
                print("Processing speech...")
                
                # Try Google Speech Recognition first
                try:
                    text = self.recognizer.recognize_google(audio)
                    print(f"Recognized: {text}")
                    return text
                except sr.UnknownValueError:
                    print("Could not understand audio")
                    return None
                except sr.RequestError:
                    print("Speech recognition service unavailable")
                    return None
                    
        except Exception as e:
            print(f"Error in listening: {e}")
            return None
    
    def speak(self, text: str):
        """Convert text to speech"""
        try:
            self.tts_engine.say(text)
            self.tts_engine.runAndWait()
        except Exception as e:
            print(f"Error in speech synthesis: {e}")
    
    def analyze_symptoms(self, patient_input: str) -> Dict:
        """Analyze patient symptoms"""
        symptoms = self.extract_symptoms(patient_input)
        severity = self.assess_severity(symptoms)
        
        analysis = {
            'symptoms_found': symptoms,
            'symptom_count': len(symptoms),
            'severity_level': severity,
            'possible_conditions': [],
            'recommended_actions': [],
            'urgent_care_needed': severity == 'high'
        }
        
        # Find possible conditions
        for symptom in symptoms:
            if symptom in self.medical_knowledge['common_symptoms']:
                analysis['possible_conditions'].extend(
                    self.medical_knowledge['common_symptoms'][symptom]
                )
        
        analysis['possible_conditions'] = list(set(analysis['possible_conditions']))[:5]
        
        # Recommend actions based on severity
        if severity == 'low':
            analysis['recommended_actions'] = [
                "Rest and monitor symptoms",
                "Drink plenty of fluids",
                "Consider over-the-counter medication if appropriate"
            ]
        elif severity == 'medium':
            analysis['recommended_actions'] = [
                "Schedule appointment with primary care physician",
                "Monitor symptoms closely",
                "Rest and avoid strenuous activity"
            ]
        else:  # high
            analysis['recommended_actions'] = [
                "Seek immediate medical attention",
                "Go to emergency room if symptoms worsen",
                "Call emergency services if experiencing severe symptoms"
            ]
        
        return analysis
    
    def extract_symptoms(self, text: str) -> List[str]:
        """Extract symptoms from text"""
        text_lower = text.lower()
        found_symptoms = []
        
        # Common symptom patterns
        symptom_patterns = {
            r'head(?:ache)?': 'headache',
            r'stomach (?:pain|ache)': 'abdominal pain',
            r'chest pain': 'chest pain',
            r'joint pain': 'joint pain',
            r'fever': 'fever',
            r'cough': 'cough',
            r'nausea': 'nausea',
            r'dizziness': 'dizziness',
            r'fatigue': 'fatigue',
            r'rash': 'rash',
            r'sore throat': 'sore throat',
            r'shortness of breath': 'shortness of breath',
            r'vomit': 'vomiting',
            r'diarrhe?a': 'diarrhea',
            r'chills': 'chills',
            r'body ache': 'body ache'
        }
        
        for pattern, symptom in symptom_patterns.items():
            if re.search(pattern, text_lower) and symptom not in found_symptoms:
                found_symptoms.append(symptom)
        
        return list(set(found_symptoms))
    
    def assess_severity(self, symptoms: List[str]) -> str:
        """Assess symptom severity"""
        severity_score = 0
        
        for symptom in symptoms:
            for severity_level, severe_symptoms in self.medical_knowledge['symptom_severity'].items():
                if symptom in severe_symptoms:
                    if severity_level == 'high':
                        severity_score += 3
                    elif severity_level == 'medium':
                        severity_score += 2
                    else:
                        severity_score += 1
        
        if severity_score >= 6:
            return 'high'
        elif severity_score >= 3:
            return 'medium'
        else:
            return 'low'
    
    def process_patient_input(self, patient_input: str) -> Dict:
        """Process patient input and generate response"""
        # Add to conversation history
        self.conversation_history.append(("Patient", patient_input))
        
        # Update patient data
        if 'description' not in self.current_patient:
            self.current_patient['description'] = patient_input
        else:
            self.current_patient['description'] += f" {patient_input}"
        
        # Analyze symptoms
        analysis = self.analyze_symptoms(patient_input)
        
        # Generate response
        response = self.generate_response(analysis, patient_input)
        
        # Log conversation
        self.data_collector.log_conversation(
            {
                'description': patient_input,
                'symptoms': analysis['symptoms_found'],
                'severity': analysis['severity_level'],
                'context': 'symptom_described',
                'timestamp': datetime.now().isoformat()
            },
            response
        )
        
        return response
    
    def generate_response(self, analysis: Dict, user_input: str) -> Dict:
        """Generate response based on analysis"""
        symptoms = analysis['symptoms_found']
        
        if not symptoms:
            return {
                'response': "I couldn't identify specific symptoms from your description. Could you please describe what you're feeling in more detail?",
                'response_type': 'request_clarification'
            }
        
        response_parts = []
        response_parts.append(f"I've identified {len(symptoms)} symptom(s): {', '.join(symptoms)}")
        
        if analysis['possible_conditions']:
            response_parts.append(f"\nPossible conditions to consider:")
            for condition in analysis['possible_conditions'][:3]:
                response_parts.append(f"• {condition}")
        
        response_parts.append(f"\nSeverity assessment: {analysis['severity_level'].upper()}")
        
        if analysis['urgent_care_needed']:
            response_parts.append("\n⚠️ **URGENT ATTENTION NEEDED**")
            response_parts.append("Please seek immediate medical care.")
        
        response_parts.append("\nRecommended actions:")
        for action in analysis['recommended_actions']:
            response_parts.append(f"• {action}")
        
        response_parts.append("\nDisclaimer: This is for informational purposes only. Please consult a healthcare professional for proper diagnosis.")
        
        response_text = '\n'.join(response_parts)
        
        return {
            'response': response_text,
            'response_type': 'diagnostic_suggestion',
            'severity': analysis['severity_level'],
            'symptoms_found': symptoms,
            'urgent_care': analysis['urgent_care_needed']
        }
    
    def record_vital_signs(self) -> Dict:
        """Record patient vital signs"""
        print("\n=== Patient Vital Signs ===")
        vitals = {}
        
        try:
            vitals['temperature'] = float(input("Temperature (°C): ").strip() or "36.5")
            vitals['heart_rate'] = int(input("Heart Rate (bpm): ").strip() or "72")
            vitals['blood_pressure'] = input("Blood Pressure (e.g., 120/80): ").strip() or "120/80"
            vitals['respiratory_rate'] = int(input("Respiratory Rate (breaths/min): ").strip() or "16")
            vitals['oxygen_saturation'] = float(input("Oxygen Saturation (%): ").strip() or "98")
            
            self.current_patient['vitals'] = vitals
            print("✓ Vital signs recorded")
            return vitals
        except ValueError:
            print("✗ Invalid input format")
            return {}
    
    def generate_patient_summary(self) -> Dict:
        """Generate patient summary"""
        if not self.current_patient:
            return {}
        
        summary = {
            'patient_id': self.current_patient.get('id', 'Unknown'),
            'symptoms': self.extract_symptoms(self.current_patient.get('description', '')),
            'symptom_count': len(self.extract_symptoms(self.current_patient.get('description', ''))),
            'vitals': self.current_patient.get('vitals', {}),
            'severity_assessment': self.assess_severity(
                self.extract_symptoms(self.current_patient.get('description', ''))
            ),
            'conversation_count': len([msg for msg in self.conversation_history if msg[0] == 'Patient']),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        return summary
    
    def save_patient_report(self) -> str:
        """Save patient report to file"""
        if not self.current_patient:
            return ""
        
        summary = self.generate_patient_summary()
        filename = f"patient_report_{summary['patient_id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("=== PATIENT MEDICAL REPORT ===\n\n")
            f.write(f"Patient ID: {summary['patient_id']}\n")
            f.write(f"Date: {summary['timestamp']}\n\n")
            
            f.write("SYMPTOMS:\n")
            for symptom in summary['symptoms']:
                f.write(f"• {symptom}\n")
            
            f.write(f"\nTotal Symptoms: {summary['symptom_count']}\n")
            f.write(f"Severity: {summary['severity_assessment'].upper()}\n\n")
            
            if summary['vitals']:
                f.write("VITAL SIGNS:\n")
                for key, value in summary['vitals'].items():
                    f.write(f"{key.replace('_', ' ').title()}: {value}\n")
            
            f.write("\nCONVERSATION HISTORY:\n")
            for speaker, message in self.conversation_history[-10:]:  # Last 10 messages
                f.write(f"{speaker}: {message}\n")
        
        print(f"✓ Report saved as {filename}")
        return filename

# ============================================
# MEDICAL DATA COLLECTOR
# ============================================

class MedicalDataCollector:
    """Collect and store medical conversation data"""
    
    def __init__(self):
        self.conversations = []
        self.symptom_frequency = Counter()
        self.severity_counts = Counter()
        self.start_time = datetime.now()
    
    def log_conversation(self, patient_data: Dict, assistant_response: Dict):
        """Log conversation data"""
        conversation_record = {
            'timestamp': datetime.now().isoformat(),
            'patient_input': patient_data.get('description', ''),
            'symptoms': patient_data.get('symptoms', []),
            'severity': patient_data.get('severity', 'unknown'),
            'assistant_response': assistant_response.get('response', ''),
            'response_type': assistant_response.get('response_type', 'unknown')
        }
        
        self.conversations.append(conversation_record)
        
        # Update frequency counters
        for symptom in patient_data.get('symptoms', []):
            self.symptom_frequency[symptom] += 1
        
        self.severity_counts[patient_data.get('severity', 'unknown')] += 1
        
        # Limit history size
        if len(self.conversations) > 1000:
            self.conversations = self.conversations[-1000:]
    
    def get_statistics(self) -> Dict:
        """Get data collection statistics"""
        return {
            'total_conversations': len(self.conversations),
            'common_symptoms': self.symptom_frequency.most_common(10),
            'severity_distribution': dict(self.severity_counts),
            'collection_duration': str(datetime.now() - self.start_time)
        }

# ============================================
# MEDICAL GUI CLASS
# ============================================

class MedicalGUI:
    """Medical Assistant GUI"""
    
    def __init__(self, assistant: DoctorAssistant):
        self.assistant = assistant
        self.root = tk.Tk()
        self.root.title("AI Doctor Assistance System")
        self.root.geometry("1200x800")
        
        # Configure style
        self.configure_styles()
        
        # Setup GUI
        self.setup_gui()
        
        # Start background updates
        self.update_stats()
    
    def configure_styles(self):
        """Configure ttk styles"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure colors
        self.root.configure(bg='#f0f8ff')
        
        # Define custom styles
        style.configure('Title.TLabel', font=('Arial', 16, 'bold'), background='#e6f2ff')
        style.configure('Heading.TLabel', font=('Arial', 12, 'bold'), background='#e6f2ff')
        style.configure('Emergency.TButton', font=('Arial', 11, 'bold'), foreground='white', background='#ff6b6b')
    
    def setup_gui(self):
        """Setup the main GUI"""
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(
            main_frame,
            text="🏥 AI Doctor Assistance System",
            style='Title.TLabel'
        )
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # Left panel - Controls
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.grid(row=1, column=0, sticky=(tk.N, tk.S, tk.W), padx=(0, 10))
        
        # Patient ID
        ttk.Label(control_frame, text="Patient ID:").grid(row=0, column=0, sticky=tk.W)
        self.patient_id_var = tk.StringVar(value=f"PAT_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        patient_entry = ttk.Entry(control_frame, textvariable=self.patient_id_var, width=20)
        patient_entry.grid(row=0, column=1, pady=5)
        
        # Control buttons
        button_width = 20
        
        ttk.Button(
            control_frame,
            text="🎤 Start Listening",
            command=self.start_listening,
            width=button_width
        ).grid(row=1, column=0, columnspan=2, pady=5)
        
        ttk.Button(
            control_frame,
            text="📝 Enter Text",
            command=self.open_text_input,
            width=button_width
        ).grid(row=2, column=0, columnspan=2, pady=5)
        
        ttk.Button(
            control_frame,
            text="💓 Record Vitals",
            command=self.record_vitals,
            width=button_width
        ).grid(row=3, column=0, columnspan=2, pady=5)
        
        ttk.Button(
            control_frame,
            text="📊 Patient Summary",
            command=self.show_summary,
            width=button_width
        ).grid(row=4, column=0, columnspan=2, pady=5)
        
        ttk.Button(
            control_frame,
            text="💾 Save Report",
            command=self.save_report,
            width=button_width
        ).grid(row=5, column=0, columnspan=2, pady=5)
        
        # Emergency button
        ttk.Button(
            control_frame,
            text="🚨 EMERGENCY",
            command=self.emergency_protocol,
            style='Emergency.TButton',
            width=button_width
        ).grid(row=6, column=0, columnspan=2, pady=20)
        
        # Status indicators
        self.status_var = tk.StringVar(value="Status: Ready")
        ttk.Label(control_frame, textvariable=self.status_var).grid(row=7, column=0, columnspan=2, pady=10)
        
        # Middle panel - Conversation
        conv_frame = ttk.LabelFrame(main_frame, text="Conversation", padding="10")
        conv_frame.grid(row=1, column=1, sticky=(tk.N, tk.S, tk.W, tk.E), padx=10)
        conv_frame.columnconfigure(0, weight=1)
        conv_frame.rowconfigure(0, weight=1)
        
        # Conversation text widget
        self.conversation_text = scrolledtext.ScrolledText(
            conv_frame,
            wrap=tk.WORD,
            width=60,
            height=30,
            font=('Arial', 10)
        )
        self.conversation_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Right panel - Analysis
        analysis_frame = ttk.LabelFrame(main_frame, text="Analysis", padding="10")
        analysis_frame.grid(row=1, column=2, sticky=(tk.N, tk.S, tk.E), padx=(10, 0))
        analysis_frame.columnconfigure(0, weight=1)
        
        # Analysis text widget
        self.analysis_text = scrolledtext.ScrolledText(
            analysis_frame,
            wrap=tk.WORD,
            width=40,
            height=15,
            font=('Arial', 10)
        )
        self.analysis_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Statistics text widget
        self.stats_text = scrolledtext.ScrolledText(
            analysis_frame,
            wrap=tk.WORD,
            width=40,
            height=13,
            font=('Arial', 9)
        )
        self.stats_text.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        
        # Bottom panel - Common symptoms
        bottom_frame = ttk.Frame(main_frame)
        bottom_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=(20, 0))
        
        ttk.Label(
            bottom_frame,
            text="Common Symptoms:",
            style='Heading.TLabel'
        ).pack(side=tk.LEFT, padx=(0, 10))
        
        self.common_symptoms_var = tk.StringVar(
            value="headache, fever, cough, fatigue, nausea, dizziness, chest pain, shortness of breath"
        )
        ttk.Label(
            bottom_frame,
            textvariable=self.common_symptoms_var
        ).pack(side=tk.LEFT)
        
        # Set initial patient
        self.assistant.current_patient = {'id': self.patient_id_var.get()}
        
    def start_listening(self):
        """Start listening for patient speech"""
        self.status_var.set("Status: Listening...")
        self.root.update()
        
        # Run in separate thread to avoid GUI freezing
        threading.Thread(target=self._listen_and_process, daemon=True).start()
    
    def _listen_and_process(self):
        """Listen and process speech in background"""
        text = self.assistant.listen()
        if text:
            self.add_to_conversation("Patient", text)
            self.root.after(0, self.process_input, text)
        else:
            self.root.after(0, lambda: self.status_var.set("Status: No speech detected"))
    
    def open_text_input(self):
        """Open text input dialog"""
        dialog = tk.Toplevel(self.root)
        dialog.title("Enter Patient Symptoms")
        dialog.geometry("500x300")
        
        ttk.Label(dialog, text="Describe your symptoms:").pack(pady=10)
        
        text_input = scrolledtext.ScrolledText(dialog, wrap=tk.WORD, height=10)
        text_input.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        
        def submit():
            text = text_input.get("1.0", tk.END).strip()
            if text:
                self.add_to_conversation("Patient", text)
                self.process_input(text)
                dialog.destroy()
        
        ttk.Button(dialog, text="Submit", command=submit).pack(pady=10)
    
    def process_input(self, text: str):
        """Process patient input"""
        self.status_var.set("Status: Analyzing...")
        self.root.update()
        
        response = self.assistant.process_patient_input(text)
        
        self.add_to_conversation("Assistant", response['response'])
        self.update_analysis(response)
        
        # Speak the response
        if response.get('response'):
            threading.Thread(
                target=self.assistant.speak,
                args=(response['response'][:500],),  # Limit speech length
                daemon=True
            ).start()
        
        self.status_var.set("Status: Ready")
    
    def add_to_conversation(self, speaker: str, message: str):
        """Add message to conversation display"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        formatted_message = f"\n[{timestamp}] {speaker}:\n{message}\n"
        
        self.conversation_text.insert(tk.END, formatted_message)
        self.conversation_text.see(tk.END)
        
        # Color coding
        if speaker == "Patient":
            self.conversation_text.tag_add("patient", "end-2c", "end-1c")
            self.conversation_text.tag_config("patient", foreground="blue")
        else:
            self.conversation_text.tag_add("assistant", "end-2c", "end-1c")
            self.conversation_text.tag_config("assistant", foreground="green")
    
    def update_analysis(self, response: Dict):
        """Update analysis display"""
        self.analysis_text.delete("1.0", tk.END)
        
        analysis_text = "=== SYMPTOM ANALYSIS ===\n\n"
        
        if response.get('symptoms_found'):
            analysis_text += f"Symptoms Identified ({len(response['symptoms_found'])}):\n"
            for symptom in response['symptoms_found']:
                analysis_text += f"• {symptom}\n"
        
        if response.get('severity'):
            analysis_text += f"\nSeverity: {response['severity'].upper()}\n"
        
        if response.get('urgent_care'):
            analysis_text += "\n⚠️ URGENT CARE NEEDED\n"
        
        if response.get('response_type'):
            analysis_text += f"\nResponse Type: {response['response_type']}\n"
        
        self.analysis_text.insert("1.0", analysis_text)
    
    def record_vitals(self):
        """Record vital signs"""
        dialog = tk.Toplevel(self.root)
        dialog.title("Record Vital Signs")
        dialog.geometry("400x300")
        
        vitals_frame = ttk.Frame(dialog, padding="20")
        vitals_frame.pack(fill=tk.BOTH, expand=True)
        
        # Vital signs fields
        fields = [
            ("Temperature (°C):", "36.5"),
            ("Heart Rate (bpm):", "72"),
            ("Blood Pressure:", "120/80"),
            ("Respiratory Rate:", "16"),
            ("Oxygen Saturation (%):", "98")
        ]
        
        entries = {}
        for i, (label, default) in enumerate(fields):
            ttk.Label(vitals_frame, text=label).grid(row=i, column=0, sticky=tk.W, pady=5)
            var = tk.StringVar(value=default)
            entry = ttk.Entry(vitals_frame, textvariable=var, width=15)
            entry.grid(row=i, column=1, pady=5, padx=(10, 0))
            entries[label] = var
        
        def save_vitals():
            try:
                vitals = {
                    'temperature': float(entries["Temperature (°C):"].get()),
                    'heart_rate': int(entries["Heart Rate (bpm):"].get()),
                    'blood_pressure': entries["Blood Pressure:"].get(),
                    'respiratory_rate': int(entries["Respiratory Rate:"].get()),
                    'oxygen_saturation': float(entries["Oxygen Saturation (%):"].get())
                }
                
                self.assistant.current_patient['vitals'] = vitals
                self.add_to_conversation("System", f"Vital signs recorded: {vitals}")
                dialog.destroy()
            except ValueError:
                messagebox.showerror("Error", "Please enter valid numeric values")
        
        ttk.Button(vitals_frame, text="Save", command=save_vitals).grid(
            row=len(fields), column=0, columnspan=2, pady=20
        )
    
    def show_summary(self):
        """Show patient summary"""
        summary = self.assistant.generate_patient_summary()
        
        summary_window = tk.Toplevel(self.root)
        summary_window.title("Patient Summary")
        summary_window.geometry("600x500")
        
        summary_text = scrolledtext.ScrolledText(
            summary_window,
            wrap=tk.WORD,
            font=('Arial', 10)
        )
        summary_text.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)
        
        summary_content = "=== PATIENT SUMMARY ===\n\n"
        summary_content += f"Patient ID: {summary.get('patient_id', 'Unknown')}\n"
        summary_content += f"Timestamp: {summary.get('timestamp', 'Unknown')}\n\n"
        
        summary_content += "SYMPTOMS:\n"
        for symptom in summary.get('symptoms', []):
            summary_content += f"• {symptom}\n"
        
        summary_content += f"\nTotal Symptoms: {summary.get('symptom_count', 0)}\n"
        summary_content += f"Severity: {summary.get('severity_assessment', 'Unknown').upper()}\n\n"
        
        if summary.get('vitals'):
            summary_content += "VITAL SIGNS:\n"
            for key, value in summary['vitals'].items():
                summary_content += f"{key.replace('_', ' ').title()}: {value}\n"
        
        summary_content += f"\nConversations: {summary.get('conversation_count', 0)}"
        
        summary_text.insert("1.0", summary_content)
        summary_text.config(state=tk.DISABLED)
    
    def save_report(self):
        """Save patient report"""
        filename = self.assistant.save_patient_report()
        if filename:
            messagebox.showinfo("Success", f"Report saved as:\n{filename}")
    
    def emergency_protocol(self):
        """Emergency protocol"""
        response = messagebox.askyesno(
            "EMERGENCY PROTOCOL",
            "Are you experiencing a medical emergency?\n\n"
            "Symptoms requiring emergency care:\n"
            "• Severe chest pain\n"
            "• Difficulty breathing\n"
            "• Severe bleeding\n"
            "• Loss of consciousness\n\n"
            "Call emergency services immediately if needed.\n\n"
            "Show emergency contact information?"
        )
        
        if response:
            self.add_to_conversation(
                "System",
                "EMERGENCY CONTACTS:\n"
                "• Emergency Services: 911 (US) / 112 (EU)\n"
                "• Poison Control: 1-800-222-1222\n"
                "• Nearest Hospital: Please check your location\n"
                "• Primary Care Physician: Contact your doctor"
            )
    
    def update_stats(self):
        """Update statistics display"""
        stats = self.assistant.data_collector.get_statistics()
        
        stats_text = "=== SYSTEM STATISTICS ===\n\n"
        stats_text += f"Total Conversations: {stats['total_conversations']}\n"
        stats_text += f"Collection Duration: {stats['collection_duration']}\n\n"
        
        stats_text += "SEVERITY DISTRIBUTION:\n"
        for severity, count in stats['severity_distribution'].items():
            stats_text += f"{severity.title()}: {count}\n"
        
        if stats['common_symptoms']:
            stats_text += "\nCOMMON SYMPTOMS:\n"
            for symptom, count in stats['common_symptoms'][:5]:
                stats_text += f"{symptom}: {count}\n"
        
        self.stats_text.delete("1.0", tk.END)
        self.stats_text.insert("1.0", stats_text)
        self.stats_text.config(state=tk.DISABLED)
        
        # Schedule next update
        self.root.after(5000, self.update_stats)
    
    def run(self):
        """Run the GUI application"""
        self.root.mainloop()

# ============================================
# DISEASE DATASET PROCESSOR
# ============================================

class DiseaseDatasetProcessor:
    """Process and manage the disease dataset"""
    
    def __init__(self, dataset_path="100k_disease_dataset.csv"):
        self.dataset_path = dataset_path
        self.df = None
        self.symptom_vocabulary = set()
        self.disease_vocabulary = set()
        self.medicine_vocabulary = set()
        self.disease_to_symptoms = {}
        self.disease_to_medicines = {}
        self.symptom_to_diseases = {}
        
    def load_dataset(self):
        """Load and process the disease dataset"""
        try:
            self.df = pd.read_csv(self.dataset_path)
            print(f"✓ Dataset loaded: {len(self.df)} records")
            
            # Process symptoms
            self.df['Symptoms_List'] = self.df['Symptoms'].apply(
                lambda x: [s.strip().lower() for s in str(x).split(',')]
            )
            
            # Process medicines
            self.df['Medicines_List'] = self.df['Medicines'].apply(
                lambda x: [m.strip() for m in str(x).split(',')] if pd.notna(x) else []
            )
            
            # Build vocabulary
            for symptoms in self.df['Symptoms_List']:
                self.symptom_vocabulary.update(symptoms)
            
            for medicines in self.df['Medicines_List']:
                self.medicine_vocabulary.update(medicines)
            
            self.disease_vocabulary = set(self.df['Disease'].unique())
            
            # Build mappings
            for _, row in self.df.iterrows():
                disease = row['Disease']
                symptoms = row['Symptoms_List']
                medicines = row['Medicines_List']
                
                self.disease_to_symptoms[disease] = symptoms
                self.disease_to_medicines[disease] = medicines
                
                for symptom in symptoms:
                    if symptom not in self.symptom_to_diseases:
                        self.symptom_to_diseases[symptom] = []
                    self.symptom_to_diseases[symptom].append(disease)
            
            print(f"✓ Vocabulary built: {len(self.symptom_vocabulary)} symptoms, "
                  f"{len(self.disease_vocabulary)} diseases, {len(self.medicine_vocabulary)} medicines")
            return True
        except Exception as e:
            print(f"✗ Error loading dataset: {e}")
            return False
    
    def find_matching_diseases(self, user_symptoms: List[str], threshold: float = 0.5):
        """Find diseases that match user symptoms"""
        user_symptoms_set = set([s.lower().strip() for s in user_symptoms])
        matches = []
        
        for disease, disease_symptoms in self.disease_to_symptoms.items():
            disease_symptoms_set = set(disease_symptoms)
            
            # Calculate similarity
            if len(user_symptoms_set) > 0:
                intersection = user_symptoms_set.intersection(disease_symptoms_set)
                similarity = len(intersection) / len(user_symptoms_set)
                
                if similarity >= threshold:
                    matches.append({
                        'disease': disease,
                        'symptoms': disease_symptoms,
                        'medicines': self.disease_to_medicines[disease],
                        'match_score': similarity,
                        'matched_symptoms': list(intersection)
                    })
        
        # Sort by match score
        matches.sort(key=lambda x: x['match_score'], reverse=True)
        return matches[:5]  # Return top 5 matches
    
    def get_all_symptoms(self):
        """Get all unique symptoms"""
        return list(self.symptom_vocabulary)
    
    def get_all_medicines(self):
        """Get all unique medicines"""
        return list(self.medicine_vocabulary)

# ============================================
# ENHANCED MEDICAL AI MODEL
# ============================================

class EnhancedMedicalAIModel:
    """Enhanced medical AI model using the dataset"""
    
    def __init__(self, dataset_path="100k_disease_dataset.csv", model_type='ensemble'):
        self.model_type = model_type
        self.dataset_processor = DiseaseDatasetProcessor(dataset_path)
        self.dataset_processor.load_dataset()
        self.vectorizer = None
        self.classifier = None
        self.symptom_encoder = None
        
        if model_type in ['ml', 'ensemble']:
            self.train_ml_model()
    
    def train_ml_model(self):
        """Train ML model on the dataset"""
        try:
            # Prepare data for ML
            X = []
            y = []
            
            for disease, symptoms in self.dataset_processor.disease_to_symptoms.items():
                # Create text representation
                symptom_text = ' '.join(symptoms)
                X.append(symptom_text)
                y.append(disease)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Vectorize symptoms
            self.vectorizer = TfidfVectorizer(max_features=200, stop_words='english')
            X_train_vec = self.vectorizer.fit_transform(X_train)
            X_test_vec = self.vectorizer.transform(X_test)
            
            # Train classifier
            self.classifier = MultinomialNB()
            self.classifier.fit(X_train_vec, y_train)
            
            # Evaluate
            train_score = self.classifier.score(X_train_vec, y_train)
            test_score = self.classifier.score(X_test_vec, y_test)
            
            print(f"✓ ML Model trained - Train accuracy: {train_score:.3f}, Test accuracy: {test_score:.3f}")
            
            # Save model
            model_data = {
                'vectorizer': self.vectorizer,
                'classifier': self.classifier,
                'train_accuracy': train_score,
                'test_accuracy': test_score
            }
            
            with open('disease_model.pkl', 'wb') as f:
                pickle.dump(model_data, f)
            
            return True
        except Exception as e:
            print(f"✗ Error training ML model: {e}")
            return False
    
    def predict_disease_ml(self, user_symptoms: List[str]):
        """Predict disease using ML model"""
        if not self.classifier or not self.vectorizer:
            return None
        
        try:
            # Convert symptoms to text
            symptom_text = ' '.join([s.lower().strip() for s in user_symptoms])
            
            # Vectorize
            X_vec = self.vectorizer.transform([symptom_text])
            
            # Predict
            prediction = self.classifier.predict(X_vec)[0]
            probabilities = self.classifier.predict_proba(X_vec)[0]
            
            # Get top predictions
            classes = self.classifier.classes_
            top_indices = probabilities.argsort()[::-1][:3]  # Top 3
            top_predictions = [
                {'disease': classes[i], 'probability': float(probabilities[i])}
                for i in top_indices if probabilities[i] > 0.1
            ]
            
            return {
                'primary_prediction': prediction,
                'top_predictions': top_predictions,
                'method': 'ml_model'
            }
        except Exception as e:
            print(f"Error in ML prediction: {e}")
            return None
    
    def predict_disease_similarity(self, user_symptoms: List[str], threshold: float = 0.3):
        """Predict disease using similarity matching"""
        return self.dataset_processor.find_matching_diseases(user_symptoms, threshold)
    
    def analyze_symptoms(self, user_input: str):
        """Analyze symptoms from user input"""
        # Extract symptoms from text
        user_symptoms = self.extract_symptoms_from_text(user_input)
        
        if not user_symptoms:
            return {
                'symptoms_found': [],
                'error': 'No specific symptoms identified. Please describe your symptoms in more detail.'
            }
        
        # Get predictions from different methods
        ml_prediction = None
        similarity_matches = []
        
        if self.model_type in ['ml', 'ensemble']:
            ml_prediction = self.predict_disease_ml(user_symptoms)
        
        similarity_matches = self.predict_disease_similarity(user_symptoms, threshold=0.3)
        
        # Combine results
        analysis = {
            'user_symptoms': user_symptoms,
            'symptom_count': len(user_symptoms),
            'ml_prediction': ml_prediction,
            'similarity_matches': similarity_matches,
            'all_symptoms': self.dataset_processor.get_all_symptoms()[:50]  # First 50 for reference
        }
        
        return analysis
    
    def extract_symptoms_from_text(self, text: str):
        """Extract symptoms from user text"""
        text_lower = text.lower()
        found_symptoms = []
        
        # Check against known symptoms
        for symptom in self.dataset_processor.symptom_vocabulary:
            if symptom in text_lower:
                found_symptoms.append(symptom)
        
        # Also look for symptom patterns
        symptom_patterns = {
            r'head(?:ache)?': 'headache',
            r'stomach (?:pain|ache)': 'abdominal pain',
            r'chest pain': 'chest pain',
            r'joint pain': 'joint pain',
            r'fever': 'fever',
            r'cough': 'cough',
            r'nausea': 'nausea',
            r'dizziness': 'dizziness',
            r'fatigue': 'fatigue',
            r'rash': 'rash'
        }
        
        for pattern, symptom in symptom_patterns.items():
            if re.search(pattern, text_lower) and symptom not in found_symptoms:
                found_symptoms.append(symptom)
        
        return list(set(found_symptoms))  # Remove duplicates
    
    def generate_response(self, analysis: Dict, user_input: str):
        """Generate medical response based on analysis"""
        user_symptoms = analysis.get('user_symptoms', [])
        
        if not user_symptoms:
            return {
                'response': "I couldn't identify specific symptoms from your description. Could you please describe what you're feeling in more detail? For example: 'I have a fever and headache' or 'My stomach hurts and I feel nauseous.'",
                'response_type': 'request_clarification',
                'suggested_symptoms': analysis.get('all_symptoms', [])[:10]
            }
        
        # Get best prediction
        best_match = None
        if analysis.get('similarity_matches'):
            best_match = analysis['similarity_matches'][0]
        
        ml_prediction = analysis.get('ml_prediction', {}).get('primary_prediction') if analysis.get('ml_prediction') else None
        
        # Build response
        response_parts = []
        response_parts.append(f"I've identified {len(user_symptoms)} symptom(s): {', '.join(user_symptoms[:5])}")
        
        if best_match and best_match['match_score'] > 0.5:
            response_parts.append(f"\n📊 **Top Match ({best_match['match_score']:.0%} similarity):**")
            response_parts.append(f"• **Condition:** {best_match['disease']}")
            response_parts.append(f"• **Common symptoms:** {', '.join(best_match['symptoms'][:5])}")
            
            if best_match['medicines']:
                response_parts.append(f"• **Common medications:** {', '.join(best_match['medicines'])}")
            
            response_parts.append(f"• **Matched symptoms:** {', '.join(best_match['matched_symptoms'])}")
        
        if ml_prediction and ml_prediction != (best_match['disease'] if best_match else None):
            response_parts.append(f"\n🤖 **AI Prediction:** {ml_prediction}")
        
        # Add general advice
        if len(user_symptoms) >= 3:
            severity = 'moderate'
            advice = "These symptoms should be evaluated by a healthcare professional."
        elif len(user_symptoms) >= 1:
            severity = 'mild'
            advice = "Monitor your symptoms. If they worsen or persist, consult a doctor."
        else:
            severity = 'unknown'
            advice = "Please provide more details about your symptoms."
        
        response_parts.append(f"\n💡 **Recommendation:**")
        response_parts.append(f"• Severity: {severity}")
        response_parts.append(f"• Advice: {advice}")
        response_parts.append(f"• Next steps: Consider consulting with a healthcare provider for accurate diagnosis.")
        
        response_text = '\n'.join(response_parts)
        
        return {
            'response': response_text,
            'response_type': 'diagnostic_suggestion',
            'severity': severity,
            'symptoms_found': user_symptoms,
            'top_match': best_match['disease'] if best_match else None,
            'medications_suggested': best_match['medicines'] if best_match else []
        }

# ============================================
# ENHANCED DOCTOR ASSISTANT
# ============================================

class EnhancedDoctorAssistant(DoctorAssistant):
    """Enhanced Doctor Assistant with dataset integration"""
    
    def __init__(self, api_key: str = None, model_type: str = 'ensemble'):
        super().__init__(api_key, model_type)
        self.medical_ai = EnhancedMedicalAIModel(model_type=model_type)
        self.dataset_stats = self.get_dataset_statistics()
    
    def get_dataset_statistics(self):
        """Get statistics about the loaded dataset"""
        if hasattr(self.medical_ai, 'dataset_processor'):
            processor = self.medical_ai.dataset_processor
            return {
                'total_diseases': len(processor.disease_vocabulary),
                'total_symptoms': len(processor.symptom_vocabulary),
                'total_medicines': len(processor.medicine_vocabulary),
                'sample_diseases': list(processor.disease_vocabulary)[:5],
                'sample_symptoms': list(processor.symptom_vocabulary)[:10]
            }
        return {}
    
    def process_patient_input(self, patient_input: str):
        """
        Process patient input with enhanced medical AI
        """
        # Add to conversation history
        self.conversation_history.append(("Patient", patient_input))
        
        # Update patient data
        if 'description' not in self.current_patient:
            self.current_patient['description'] = patient_input
        else:
            self.current_patient['description'] += f" {patient_input}"
        
        # Get enhanced medical analysis
        analysis = self.medical_ai.analyze_symptoms(patient_input)
        response = self.medical_ai.generate_response(analysis, patient_input)
        
        # Log conversation
        self.data_collector.log_conversation(
            {
                'description': patient_input,
                'symptoms': analysis.get('user_symptoms', []),
                'severity': response.get('severity', 'unknown'),
                'context': 'symptom_described',
                'timestamp': datetime.now().isoformat()
            },
            response
        )
        
        return response

# ============================================
# ENHANCED MEDICAL GUI
# ============================================

class EnhancedMedicalGUI(MedicalGUI):
    """Enhanced GUI with dataset integration"""
    
    def __init__(self, assistant: EnhancedDoctorAssistant):
        super().__init__(assistant)
        self.root.title("Enhanced AI Doctor Assistance System")
        self.setup_enhanced_gui()
    
    def setup_enhanced_gui(self):
        """Add enhanced features to the GUI"""
        # Add dataset statistics button
        main_frame = self.root.children['!frame']
        control_frame = main_frame.children['!labelframe']
        
        ttk.Button(
            control_frame,
            text="📚 Dataset Info",
            command=self.show_dataset_info,
            width=20
        ).grid(row=8, column=0, columnspan=2, pady=5)
    
    def show_dataset_info(self):
        """Show dataset information"""
        stats = self.assistant.dataset_stats
        
        info_window = tk.Toplevel(self.root)
        info_window.title("Medical Dataset Information")
        info_window.geometry("600x400")
        
        notebook = ttk.Notebook(info_window)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Statistics tab
        stats_frame = ttk.Frame(notebook)
        notebook.add(stats_frame, text="📊 Statistics")
        
        stats_text = scrolledtext.ScrolledText(stats_frame, wrap=tk.WORD)
        stats_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        stats_text.insert(tk.END, "MEDICAL DATASET OVERVIEW\n")
        stats_text.insert(tk.END, "="*40 + "\n\n")
        
        if stats:
            stats_text.insert(tk.END, f"Total Diseases: {stats['total_diseases']}\n")
            stats_text.insert(tk.END, f"Total Symptoms: {stats['total_symptoms']}\n")
            stats_text.insert(tk.END, f"Total Medicines: {stats['total_medicines']}\n\n")
            
            stats_text.insert(tk.END, "Sample Diseases:\n")
            for disease in stats['sample_diseases']:
                stats_text.insert(tk.END, f"  • {disease}\n")
            
            stats_text.insert(tk.END, "\nSample Symptoms:\n")
            for symptom in stats['sample_symptoms']:
                stats_text.insert(tk.END, f"  • {symptom}\n")
        else:
            stats_text.insert(tk.END, "Dataset not loaded.\n")
        
        stats_text.config(state=tk.DISABLED)
        
        # Symptom explorer tab
        explorer_frame = ttk.Frame(notebook)
        notebook.add(explorer_frame, text="🔍 Symptom Explorer")
        
        explorer_text = scrolledtext.ScrolledText(explorer_frame, wrap=tk.WORD)
        explorer_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        explorer_text.insert(tk.END, "SYMPTOM EXPLORER\n")
        explorer_text.insert(tk.END, "="*40 + "\n\n")
        
        if hasattr(self.assistant.medical_ai, 'dataset_processor'):
            processor = self.assistant.medical_ai.dataset_processor
            
            # Get common symptoms
            symptom_counts = {}
            for symptoms in processor.df['Symptoms_List']:
                for symptom in symptoms:
                    symptom_counts[symptom] = symptom_counts.get(symptom, 0) + 1
            
            common_symptoms = sorted(symptom_counts.items(), key=lambda x: x[1], reverse=True)[:20]
            
            explorer_text.insert(tk.END, "Most Common Symptoms:\n")
            for symptom, count in common_symptoms:
                explorer_text.insert(tk.END, f"  • {symptom}: {count} occurrences\n")
        
        explorer_text.config(state=tk.DISABLED)

# ============================================
# MAIN FUNCTIONS
# ============================================

def run_enhanced_system():
    """Run the enhanced doctor assistance system"""
    print("="*70)
    print("🏥 ENHANCED AI DOCTOR ASSISTANCE SYSTEM")
    print("="*70)
    print("\n⚠️  MEDICAL DISCLAIMER:")
    print("   This system uses a medical dataset for educational purposes.")
    print("   It is NOT a substitute for professional medical advice.")
    print("   Always consult qualified healthcare providers for medical concerns.")
    print("\n" + "="*70)
    
    # Check for dataset
    if not os.path.exists("100k_disease_dataset.csv"):
        print("\n⚠️  Dataset file '100k_disease_dataset.csv' not found!")
        print("   Please ensure the dataset file is in the same directory.")
        response = input("   Continue with basic system? (y/n): ").lower()
        if response != 'y':
            return
        assistant = DoctorAssistant()
    else:
        # Ask for model type
        print("\nSelect AI Model Type:")
        print("1. Rule-Based System")
        print("2. Machine Learning Model")
        print("3. Ensemble (Recommended)")
        
        model_choice = input("Enter choice (1-3): ").strip()
        model_type = 'rule_based' if model_choice == '1' else 'ml' if model_choice == '2' else 'ensemble'
        
        # Initialize enhanced assistant
        assistant = EnhancedDoctorAssistant(model_type=model_type)
    
    # Check microphone availability
    try:
        with sr.Microphone() as source:
            print("✓ Microphone detected")
    except:
        print("⚠ No microphone found. Text input only available.")
    
    # Choose interface mode
    print("\nSelect interface mode:")
    print("1. GUI Mode (Recommended)")
    print("2. Console Mode")
    
    choice = input("Enter choice (1 or 2): ").strip()
    
    if choice == "1":
        if isinstance(assistant, EnhancedDoctorAssistant):
            gui = EnhancedMedicalGUI(assistant)
        else:
            gui = MedicalGUI(assistant)
        gui.run()
    else:
        run_enhanced_console_mode(assistant)

def run_enhanced_console_mode(assistant):
    """Run enhanced console mode"""
    print("\n" + "="*70)
    print("Enhanced Console Mode - AI Doctor Assistance System")
    print("="*70)
    
    # Show dataset info if available
    if hasattr(assistant, 'dataset_stats') and assistant.dataset_stats:
        stats = assistant.dataset_stats
        print(f"\n📚 Loaded Dataset:")
        print(f"   Diseases: {stats['total_diseases']}")
        print(f"   Symptoms: {stats['total_symptoms']}")
        print(f"   Medicines: {stats['total_medicines']}")
    
    print("\nCommands:")
    print("  'new' - Start new patient session")
    print("  'listen' - Listen for patient description")
    print("  'text' - Enter patient symptoms manually")
    print("  'analyze' - Analyze current symptoms")
    print("  'symptoms' - List common symptoms")
    print("  'vitals' - Record vital signs")
    print("  'summary' - Show patient summary")
    print("  'dataset' - Show dataset information")
    print("  'train' - Train/retrain ML model")
    print("  'save' - Save patient report")
    print("  'exit' - Quit")
    print("\n" + "="*70)
    
    current_patient = None
    
    while True:
        command = input("\nEnter command: ").strip().lower()
        
        if command == 'exit':
            print("Exiting Enhanced Doctor Assistance System. Stay healthy!")
            break
            
        elif command == 'new':
            patient_id = input("Enter Patient ID (or press Enter for auto-generated): ").strip()
            if not patient_id:
                patient_id = f"PAT_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            assistant.current_patient = {'id': patient_id}
            assistant.conversation_history.clear()
            current_patient = patient_id
            
            print(f"\nNew patient session started: {patient_id}")
            print("Please describe your symptoms when ready.")
            
        elif command == 'listen':
            if not current_patient:
                print("Please start a new patient session first ('new' command).")
                continue
                
            print("\nListening for patient description... (speak now)")
            text = assistant.listen(timeout=5, phrase_time_limit=15)
            if text:
                print(f"\nPatient: {text}")
                response = assistant.process_patient_input(text)
                print(f"\nAssistant: {response['response']}")
                assistant.speak(response['response'])
            else:
                print("No speech detected.")
                
        elif command == 'text':
            if not current_patient:
                print("Please start a new patient session first ('new' command).")
                continue
                
            text = input("Enter patient symptoms: ").strip()
            if text:
                response = assistant.process_patient_input(text)
                print(f"\nAssistant: {response['response']}")
                assistant.speak(response['response'])
        
        elif command == 'analyze':
            if not current_patient or 'description' not in assistant.current_patient:
                print("No patient symptoms to analyze. Please describe symptoms first.")
                continue
                
            text = assistant.current_patient.get('description', '')
            if text:
                if hasattr(assistant.medical_ai, 'analyze_symptoms'):
                    analysis = assistant.medical_ai.analyze_symptoms(text)
                    print("\n📊 Symptom Analysis:")
                    print(f"   Symptoms found: {len(analysis.get('user_symptoms', []))}")
                    if analysis.get('user_symptoms'):
                        print(f"   List: {', '.join(analysis['user_symptoms'])}")
                    
                    if analysis.get('ml_prediction'):
                        pred = analysis['ml_prediction']
                        print(f"\n🤖 ML Prediction: {pred.get('primary_prediction')}")
                    
                    if analysis.get('similarity_matches'):
                        match = analysis['similarity_matches'][0]
                        print(f"\n🔍 Top Match: {match['disease']} ({match['match_score']:.0%} match)")
        
        elif command == 'symptoms':
            if hasattr(assistant.medical_ai, 'dataset_processor'):
                processor = assistant.medical_ai.dataset_processor
                symptoms = list(processor.symptom_vocabulary)[:20]
                print("\nCommon Symptoms (first 20):")
                for i, symptom in enumerate(symptoms, 1):
                    print(f"  {i:2}. {symptom}")
                    
        elif command == 'vitals':
            if not current_patient:
                print("Please start a new patient session first ('new' command).")
                continue
                
            vitals = assistant.record_vital_signs()
            print(f"\nVital signs recorded for {current_patient}")
            
        elif command == 'summary':
            if not current_patient:
                print("No active patient session.")
                continue
                
            summary = assistant.generate_patient_summary()
            print(f"\nPatient Summary for {summary['patient_id']}:")
            print(f"Symptoms ({summary['symptom_count']}): {', '.join(summary['symptoms'])}")
            print(f"Severity: {summary['severity_assessment']}")
        
        elif command == 'dataset':
            if hasattr(assistant, 'dataset_stats'):
                stats = assistant.dataset_stats
                print(f"\nDataset Statistics:")
                print(f"  Total Diseases: {stats.get('total_diseases', 'N/A')}")
                print(f"  Total Symptoms: {stats.get('total_symptoms', 'N/A')}")
                print(f"  Total Medicines: {stats.get('total_medicines', 'N/A')}")
            
        elif command == 'train':
            print("\nTraining machine learning model...")
            if hasattr(assistant.medical_ai, 'train_ml_model'):
                success = assistant.medical_ai.train_ml_model()
                if success:
                    print("Model training completed successfully.")
                else:
                    print("Model training failed.")
            else:
                print("This assistant doesn't support ML training.")
                
        elif command == 'save':
            if not current_patient:
                print("No active patient session to save.")
                continue
                
            filename = assistant.save_patient_report()
            print(f"Patient report saved to: {filename}")
            
        else:
            print("Unknown command. Type 'exit' to quit or try another command.")

def main():
    """Main function to run the enhanced system"""
    run_enhanced_system()

if __name__ == "__main__":
    main()