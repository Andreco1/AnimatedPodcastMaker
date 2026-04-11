# Automated Animated Podcast Generator

Convert audio conversations into fully animated podcast videos automatically.

This project processes two separate audio tracks, detects the active speaker, and dynamically generates animations to create a synchronized, engaging video ready for publishing.

---

## Features

- Dual Audio Track Support  
  Handles two independent audio tracks (e.g., host & guest)

- Active Speaker Detection  
  Identifies who is speaking at any given moment

- Dynamic Animations  
  Randomized animation selection for more natural visuals

- Automatic Video Composition  
  End-to-end pipeline from audio to animation to final video

- Fast Processing  
  Optimized workflow for efficient rendering

---

## Tech Stack

- Python  
- MoviePy  
- Librosa (audio processing)  
- NumPy  

---

## How It Works

1. Load two audio tracks  
2. Analyze amplitude / energy to detect active speaker  
3. Assign animations based on speaker activity  
4. Randomize animation clips for natural variation  
5. Render final video with synchronized audio  

---

## Usage

```bash
python podcast_animator.py
