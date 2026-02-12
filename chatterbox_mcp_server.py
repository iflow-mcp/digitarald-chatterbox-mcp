#!/usr/bin/env python3
"""
Chatterbox TTS MCP Server

A simplified Model Context Protocol server that generates speech from text and plays it automatically.
Uses persistent audio file storage with 24-hour retention and provides progress notifications to keep users informed.
"""

import argparse
import asyncio
import atexit
import base64
import hashlib
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional, Dict
import weakref

import torch
import torchaudio as ta
from mcp.server.fastmcp import FastMCP, Context
try:
    from chatterbox.tts import ChatterboxTTS
    CHATTERBOX_AVAILABLE = True
except ImportError:
    CHATTERBOX_AVAILABLE = False
    ChatterboxTTS = None
from mcp.types import (
    ToolAnnotations,
    SamplingMessage,
    TextContent,
    EmbeddedResource,
    BlobResourceContents,
    TextResourceContents,
    Completion
)
from pydantic import AnyUrl
import base64


# Global model instance - will be loaded on first use
_model = None
_model_loading_lock = asyncio.Lock()

# Global dictionary to track generated audio files
_generated_audio_files: Dict[str, Dict] = {}
_audio_files_lock = threading.RLock()

# Track active background threads for cleanup
_active_threads: Dict[int, threading.Thread] = {}
_threads_lock = threading.Lock()

# Audio storage directory - will be initialized based on configuration
_audio_storage_dir: Optional[Path] = None

# Audio prompt path for voice cloning - will be set from command line arguments
_audio_prompt_path: Optional[str] = None

# Auto-load model flag - will be set from command line arguments
_auto_load_model: bool = False

# Audio TTL (time to live) configuration - will be set from command line arguments
_audio_ttl_hours: int = 1

# TTS engine selection - will be set from command line arguments
_tts_engine: str = "chatterbox"


def _get_default_audio_storage_dir() -> Path:
    """Get the default audio storage directory."""
    return Path.home() / ".chatterbox" / "audio"


def _initialize_audio_storage_dir(custom_path: Optional[str] = None) -> Path:
    """Initialize the audio storage directory based on configuration.
    
    Priority order:
    1. Command line argument (custom_path parameter)
    2. CHATTERBOX_AUDIO_DIR environment variable
    3. Default: ~/.chatterbox/audio
    """
    global _audio_storage_dir
    
    if custom_path:
        audio_dir = Path(custom_path).expanduser().resolve()
    else:
        env_path = os.getenv("CHATTERBOX_AUDIO_DIR")
        if env_path:
            audio_dir = Path(env_path).expanduser().resolve()
        else:
            audio_dir = _get_default_audio_storage_dir()
    
    # Create the directory if it doesn't exist
    audio_dir.mkdir(parents=True, exist_ok=True)
    _audio_storage_dir = audio_dir
    
    return audio_dir


def _load_configuration(args) -> None:
    """Load configuration from command line arguments and environment variables.
    
    Priority order:
    1. Command line arguments (highest priority)
    2. Environment variables
    3. Default values (lowest priority)
    """
    global _auto_load_model, _audio_ttl_hours, _tts_engine, _audio_prompt_path
    
    # Auto-load model (command line only)
    _auto_load_model = args.auto_load_model
    
    # Audio TTL hours
    if args.audio_ttl_hours is not None:
        _audio_ttl_hours = args.audio_ttl_hours
    else:
        env_ttl = os.getenv("CHATTERBOX_AUDIO_TTL_HOURS")
        if env_ttl:
            try:
                _audio_ttl_hours = int(env_ttl)
            except ValueError:
                print(f"Warning: Invalid CHATTERBOX_AUDIO_TTL_HOURS value '{env_ttl}', using default of 1 hour")
                _audio_ttl_hours = 1
        else:
            _audio_ttl_hours = 1
    
    # TTS engine
    if args.tts_engine is not None:
        _tts_engine = args.tts_engine
    else:
        env_engine = os.getenv("CHATTERBOX_TTS_ENGINE")
        if env_engine and env_engine.lower() in ["chatterbox", "say"]:
            _tts_engine = env_engine.lower()
        elif env_engine:
            print(f"Warning: Invalid CHATTERBOX_TTS_ENGINE value '{env_engine}', using default 'chatterbox'")
            _tts_engine = "chatterbox"
        else:
            _tts_engine = "chatterbox"
    
    # Audio prompt path (command line only)
    _audio_prompt_path = args.audio_prompt_path


def _setup_torch_device():
    """Setup PyTorch device and patch torch.load for MPS compatibility."""
    # Detect device (Mac with M1/M2/M3/M4)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    map_location = torch.device(device)

    # Patch torch.load to handle device mapping
    torch_load_original = torch.load
    
    def patched_torch_load(*args, **kwargs):
        if 'map_location' not in kwargs:
            kwargs['map_location'] = map_location
        return torch_load_original(*args, **kwargs)

    torch.load = patched_torch_load
    return device


async def _generate_speech_with_say(
    text: str, 
    ctx: Context, 
    exaggeration: float = 0.5, 
    cfg_weight: float = 0.5
) -> str:
    """Generate speech using macOS 'say' command and return the file path.
    
    Args:
        text: The text to convert to speech
        ctx: MCP context for progress updates
        exaggeration: Not used for 'say' but kept for API compatibility
        cfg_weight: Not used for 'say' but kept for API compatibility
    
    Returns:
        The path to the generated audio file
    """
    try:
        await ctx.info(f"🍎 Generating speech with macOS 'say' for: '{text[:50]}{'...' if len(text) > 50 else ''}'")
        
        # Generate resource ID for the audio file
        resource_id = await _generate_audio_resource_id(text, ctx)
        audio_file_path = _create_audio_file_path(resource_id)
        
        await ctx.report_progress(0.2, 1.0, "Starting macOS 'say' synthesis...")
        
        # Use the 'say' command to generate speech and save to file
        # -o flag saves to file instead of playing directly
        # --data-format=LEF32@22050 ensures consistent format
        cmd = [
            "say", 
            "-o", audio_file_path,
            "--data-format=LEF32@22050",
            text
        ]
        
        # Run the say command
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        
        if result.returncode != 0:
            raise RuntimeError(f"'say' command failed: {result.stderr}")
        
        await ctx.report_progress(0.8, 1.0, "Converting audio format...")
        
        # Convert to WAV format for consistency (say outputs AIFF by default)
        temp_wav_path = audio_file_path.replace('.wav', '_temp.wav')
        convert_cmd = [
            "ffmpeg", "-i", audio_file_path, 
            "-acodec", "pcm_s16le", 
            "-ar", "22050", 
            "-ac", "1",
            "-y",  # Overwrite output file
            temp_wav_path
        ]
        
        # Try ffmpeg conversion, fall back to original if ffmpeg not available
        try:
            convert_result = subprocess.run(convert_cmd, capture_output=True, text=True, timeout=15)
            if convert_result.returncode == 0:
                # Replace original with converted version
                os.replace(temp_wav_path, audio_file_path)
                await ctx.info("🔄 Audio converted to WAV format")
            else:
                # Keep original format if conversion fails
                if os.path.exists(temp_wav_path):
                    os.remove(temp_wav_path)
                await ctx.info("ℹ️ Using original audio format (ffmpeg conversion failed)")
        except (subprocess.TimeoutExpired, FileNotFoundError):
            # ffmpeg not available or timeout, keep original
            if os.path.exists(temp_wav_path):
                os.remove(temp_wav_path)
            await ctx.info("ℹ️ Using original audio format (ffmpeg not available)")
        
        # Store the audio file info
        _store_audio_file(resource_id, audio_file_path, text, exaggeration, cfg_weight)
        await ctx.info(f"💾 Audio saved to: {Path(audio_file_path).name}")
        await ctx.info(f"🔗 Audio resource available at: {resource_id}")
        
        return audio_file_path
        
    except subprocess.TimeoutExpired:
        raise RuntimeError("macOS 'say' command timed out")
    except Exception as e:
        raise RuntimeError(f"Failed to generate speech with 'say': {str(e)}")


async def _generate_speech_with_chatterbox(
    text: str, 
    ctx: Context, 
    exaggeration: float = 0.5, 
    cfg_weight: float = 0.5
) -> str:
    """Generate speech using Chatterbox TTS and return the file path.
    
    Args:
        text: The text to convert to speech
        ctx: MCP context for progress updates
        exaggeration: Exaggeration parameter for Chatterbox TTS
        cfg_weight: CFG weight parameter for Chatterbox TTS
    
    Returns:
        The path to the generated audio file
    """
    try:
        model = await _get_model(ctx)
        
        # Check if running in simulation mode
        if model == "simulated":
            await ctx.info(f"🎤 Simulating speech generation for: '{text[:50]}{'...' if len(text) > 50 else ''}'")
            await ctx.report_progress(0.0, 1.0, "Simulating speech generation...")
            await asyncio.sleep(0.1)
            
            # Create a simple dummy audio file for testing
            resource_id = await _generate_audio_resource_id(text, ctx)
            audio_file_path = _create_audio_file_path(resource_id)
            
            # Create a minimal WAV file header
            import struct
            sample_rate = 22050
            duration = 1.0  # 1 second
            num_samples = int(sample_rate * duration)
            
            with open(audio_file_path, 'wb') as f:
                # WAV header
                f.write(b'RIFF')
                f.write(struct.pack('<I', 36 + num_samples * 2))
                f.write(b'WAVE')
                f.write(b'fmt ')
                f.write(struct.pack('<I', 16))
                f.write(struct.pack('<H', 1))  # PCM
                f.write(struct.pack('<H', 1))  # Mono
                f.write(struct.pack('<I', sample_rate))
                f.write(struct.pack('<I', sample_rate * 2))
                f.write(struct.pack('<H', 2))  # Block align
                f.write(struct.pack('<H', 16))  # Bits per sample
                f.write(b'data')
                f.write(struct.pack('<I', num_samples * 2))
                # Write silence
                f.write(b'\x00' * (num_samples * 2))
            
            await ctx.report_progress(0.7, 1.0, "Speech generated (simulated)...")
            await ctx.info(f"💾 Audio saved to persistent file: {Path(audio_file_path).name}")
            
            _store_audio_file(resource_id, audio_file_path, text, exaggeration, cfg_weight)
            await ctx.info(f"🔗 Audio resource available at: {resource_id}")
            
            return audio_file_path
        
        await ctx.info(f"🎤 Generating speech with Chatterbox TTS for: '{text[:50]}{'...' if len(text) > 50 else ''}'")
        
        await ctx.report_progress(0.0, 1.0, "Starting speech generation...")
        await asyncio.sleep(0.1)
        
        # Generate the audio with optional voice prompt
        generation_kwargs = {
            "text": text,
            "exaggeration": exaggeration,
            "cfg_weight": cfg_weight
        }
        
        # Add voice prompt if available (for voice cloning)
        if _audio_prompt_path:
            await ctx.info(f"🎵 Using voice prompt: {Path(_audio_prompt_path).name}")
            generation_kwargs["audio_prompt_path"] = _audio_prompt_path
        
        wav = model.generate(**generation_kwargs)
        
        await ctx.report_progress(0.7, 1.0, "Speech generated...")
        
        resource_id = await _generate_audio_resource_id(text, ctx)
        
        # Create persistent audio file instead of temporary file
        audio_file_path = _create_audio_file_path(resource_id)
        
        ta.save(audio_file_path, wav, model.sr)
        await ctx.info(f"💾 Audio saved to persistent file: {Path(audio_file_path).name}")
        
        _store_audio_file(resource_id, audio_file_path, text, exaggeration, cfg_weight)
        await ctx.info(f"🔗 Audio resource available at: {resource_id}")
        
        return audio_file_path
        
    except Exception as e:
        raise RuntimeError(f"Failed to generate speech with Chatterbox TTS: {str(e)}")


def _check_say_availability() -> bool:
    """Check if macOS 'say' command is available."""
    try:
        # Test with a simple command to check if 'say' is available
        result = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=5)
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
        return False


async def _get_model(ctx: Context):
    """Get the initialized TTS model, loading it if necessary with progress updates."""
    global _model
    
    async with _model_loading_lock:
        if _model is not None:
            return _model
        
        # Check if Chatterbox is available
        if not CHATTERBOX_AVAILABLE:
            await ctx.info("⚠️  Chatterbox TTS not available, running in simulation mode")
            await ctx.info("ℹ️  Install chatterbox-tts for full functionality")
            _model = "simulated"
            return _model
        
        # Load the model
        await ctx.info("🔄 Loading Chatterbox TTS model...")
        await ctx.report_progress(0.0, 1.0, "Initializing PyTorch device...")
        await asyncio.sleep(0.1)
        
        device = _setup_torch_device()
        await ctx.info(f"📱 Using device: {device}")
        
        await ctx.report_progress(0.2, 1.0, "Loading model weights...")
        await asyncio.sleep(0.1)
        
        _model = ChatterboxTTS.from_pretrained(device=device)
        
        await ctx.report_progress(1.0, 1.0, "Model loaded successfully!")
        await ctx.info("✅ Chatterbox TTS model ready!")
        
        return _model


async def _generate_audio_resource_id(text: str, ctx: Context) -> str:
    """Generate a unique resource ID for an audio file using LLM completion via MCP sampling."""
    try:
        # Use MCP's sampling to generate a creative, descriptive ID
        sampling_prompt = f"""Generate a short, creative, URL-friendly resource identifier (2-4 words, no spaces, lowercase with hyphens) for an audio file containing this text:

"{text[:200]}{'...' if len(text) > 200 else ''}"

The identifier should:
- Be descriptive of the content
- Use only lowercase letters, numbers, and hyphens
- Be 2-4 words maximum
- Be unique and memorable

Examples:
- "morning-coffee-thoughts"
- "galaxy-exploration-facts"
- "wisdom-quotes-collection"

Return only the identifier, nothing else:"""

        # Request LLM completion from the client
        result = await ctx.session.create_message(
            messages=[
                SamplingMessage(
                    role="user", 
                    content=TextContent(
                        type="text",
                        text=sampling_prompt
                    )
                )
            ],
            max_tokens=50
        )
        
        if result and hasattr(result, 'content'):
            # Try to extract text from the response
            response_text = str(result.content)
            if response_text:
                resource_id = response_text.strip().lower()
                # Clean up the response to ensure it's URL-friendly
                resource_id = re.sub(r'[^a-z0-9\-]', '-', resource_id)
                resource_id = re.sub(r'-+', '-', resource_id).strip('-')
                if resource_id and len(resource_id) > 0:
                    return f"chatterbox://audio/{resource_id}"
        
    except Exception as e:
        await ctx.info(f"ℹ️ LLM resource ID generation failed, using fallback: {str(e)}")
    
    # Fallback: Create a hash based on text content and current timestamp for uniqueness
    content_hash = hashlib.md5(f"{text}_{time.time()}".encode()).hexdigest()[:8]
    # Extract first few words for readability
    words = text.split()[:3]
    clean_words = []
    for w in words:
        clean_word = re.sub(r'[^a-zA-Z0-9]', '', w).lower()
        if clean_word:
            clean_words.append(clean_word)
    
    text_part = "_".join(clean_words)[:20]
    if text_part:
        return f"chatterbox://audio/{text_part}_{content_hash}"
    else:
        return f"chatterbox://audio/audio_{content_hash}"


def _store_audio_file(resource_id: str, file_path: str, text: str, exaggeration: float, cfg_weight: float):
    """Store information about a generated audio file."""
    global _generated_audio_files
    with _audio_files_lock:
        _generated_audio_files[resource_id] = {
            "file_path": file_path,
            "text": text,
            "exaggeration": exaggeration,
            "cfg_weight": cfg_weight,
            "created_at": time.time(),
            "engine": _tts_engine
        }


def _create_audio_file_path(resource_id: str) -> str:
    """Create a file path for storing an audio file based on its resource ID."""
    # Ensure audio storage directory is initialized
    if _audio_storage_dir is None:
        _initialize_audio_storage_dir()
    
    assert _audio_storage_dir is not None  # For type checker
    
    # Extract the meaningful part from the resource ID for filename
    filename_part = resource_id.replace("chatterbox://audio/", "")
    # Ensure filename is filesystem-safe
    safe_filename = re.sub(r'[^a-zA-Z0-9_\-]', '_', filename_part)
    return str(_audio_storage_dir / f"{safe_filename}.wav")


def _load_existing_audio_files():
    """Load existing audio files from storage directory on startup."""
    global _generated_audio_files
    
    # Ensure audio storage directory is initialized
    if _audio_storage_dir is None:
        _initialize_audio_storage_dir()
    
    assert _audio_storage_dir is not None  # For type checker
    
    if not _audio_storage_dir.exists():
        return
    
    current_time = time.time()
    max_age_seconds = _audio_ttl_hours * 3600  # Use configurable TTL
    
    loaded_count = 0
    cleaned_count = 0
    
    with _audio_files_lock:
        for wav_file in _audio_storage_dir.glob("*.wav"):
            try:
                # Check file age
                file_age = current_time - wav_file.stat().st_mtime
                
                if file_age > max_age_seconds:
                    # File is too old, remove it
                    wav_file.unlink()
                    cleaned_count += 1
                else:
                    # File is valid, create a resource entry for it
                    filename_base = wav_file.stem
                    resource_id = f"chatterbox://audio/{filename_base}"
                    _generated_audio_files[resource_id] = {
                        "file_path": str(wav_file),
                        "text": "Loaded from storage",
                        "exaggeration": 0.5,
                        "cfg_weight": 0.5,
                        "created_at": wav_file.stat().st_mtime,
                        "engine": "unknown"  # Engine info not available for old files
                    }
                    loaded_count += 1
            
            except (OSError, IOError):
                # Skip files we can't read
                continue
    
    if loaded_count > 0 or cleaned_count > 0:
        print(f"📂 Loaded {loaded_count} existing audio files, cleaned up {cleaned_count} old files")


def _cleanup_old_audio_files(max_age_hours: Optional[int] = None):
    """Clean up audio files older than the specified number of hours."""
    global _generated_audio_files
    
    if max_age_hours is None:
        max_age_hours = _audio_ttl_hours
    
    # Ensure max_age_hours is a valid integer
    if max_age_hours is None or max_age_hours <= 0:
        max_age_hours = 1  # Default to 1 hour
    
    current_time = time.time()
    max_age_seconds = max_age_hours * 3600
    
    to_remove = []
    
    with _audio_files_lock:
        for resource_id, info in list(_generated_audio_files.items()):
            file_age = current_time - info["created_at"]
            if file_age > max_age_seconds:
                to_remove.append((resource_id, info["file_path"]))
        
        # Remove from tracking and delete files
        for resource_id, file_path in to_remove:
            try:
                if os.path.exists(file_path):
                    os.remove(file_path)
                del _generated_audio_files[resource_id]
            except (OSError, IOError):
                # File might already be gone, just remove from tracking
                if resource_id in _generated_audio_files:
                    del _generated_audio_files[resource_id]
    
    return len(to_remove)


def _cleanup_thread(thread_id: int):
    """Remove completed thread from tracking."""
    with _threads_lock:
        if thread_id in _active_threads:
            del _active_threads[thread_id]


def _cleanup_all_resources():
    """Clean up all resources on shutdown."""
    with _audio_files_lock:
        _generated_audio_files.clear()
    
    with _threads_lock:
        threads_to_wait = list(_active_threads.values())
        _active_threads.clear()
    
    for thread in threads_to_wait:
        if thread.is_alive():
            thread.join(timeout=1.0)


# Register cleanup function to run on exit
atexit.register(_cleanup_all_resources)


# Create the MCP server
mcp = FastMCP("Chatterbox TTS")

@mcp.resource("chatterbox://audio/{resource_id}", mime_type="audio/wav")
def get_audio_file(resource_id: str) -> bytes:
    """Get an audio file by its resource ID."""
    full_resource_id = f"chatterbox://audio/{resource_id}"
    
    with _audio_files_lock:
        if full_resource_id in _generated_audio_files:
            file_path = _generated_audio_files[full_resource_id]["file_path"]
            try:
                with open(file_path, 'rb') as f:
                    return f.read()
            except (OSError, IOError) as e:
                # File might have been deleted, clean up the reference
                del _generated_audio_files[full_resource_id]
                raise FileNotFoundError(f"Audio file not found: {resource_id}") from e
    
    raise FileNotFoundError(f"Audio resource not found: {resource_id}")


# Add completion support for audio resources
@mcp._mcp_server.completion()
async def handle_completion(ref, argument):
    """Handle completion requests for audio resources."""
    if ref.type == "resource" and ref.uri.startswith("chatterbox://audio/"):
        # Get available audio resource IDs
        with _audio_files_lock:
            audio_ids = []
            for resource_id in _generated_audio_files.keys():
                if resource_id.startswith("chatterbox://audio/"):
                    # Extract just the ID part (after chatterbox://audio/)
                    audio_id = resource_id.replace("chatterbox://audio/", "")
                    if argument and argument.lower() in audio_id.lower():
                        audio_ids.append(audio_id)
                    elif not argument:
                        audio_ids.append(audio_id)
            
            if audio_ids:
                return Completion(
                    values=audio_ids,
                    total=len(audio_ids),
                    hasMore=False
                )
    
    return Completion(values=[], total=0, hasMore=False)


@mcp.tool(annotations=ToolAnnotations(title="Text to Speech", readOnlyHint=True))
async def speak_text(
    text: str,
    ctx: Context,
    exaggeration: float = 0.5,
    cfg_weight: float = 0.5
) -> EmbeddedResource:
    """
    Speak the provided text back to the user using TTS. Use this tool when the user asks you to speak or say something. 
    For general use, default settings work well. For fast speakers, try cfg_weight ~0.3. For expressive/dramatic speech, use cfg_weight ~0.3 and exaggeration ~0.7+.
    
    Returns the generated audio as an embedded resource that can be played directly.
    """
    try:
        with _audio_files_lock:
            current_files_count = len(_generated_audio_files)
        
        if current_files_count > 10:
            cleaned_count = _cleanup_old_audio_files(24)
            if cleaned_count > 0:
                await ctx.info(f"🧹 Cleaned up {cleaned_count} old audio files")
        
        # Generate audio based on selected TTS engine
        if _tts_engine == "say":
            # Check if 'say' command is available
            if not _check_say_availability():
                await ctx.error("❌ macOS 'say' command not available. Falling back to Chatterbox TTS.")
                audio_file_path = await _generate_speech_with_chatterbox(text, ctx, exaggeration, cfg_weight)
            else:
                audio_file_path = await _generate_speech_with_say(text, ctx, exaggeration, cfg_weight)
        else:
            # Default to Chatterbox TTS
            audio_file_path = await _generate_speech_with_chatterbox(text, ctx, exaggeration, cfg_weight)
        
        await ctx.session.send_resource_list_changed()
        
        with open(audio_file_path, 'rb') as f:
            audio_data = f.read()
        
        await ctx.report_progress(0.9, 1.0, "Starting audio playback...")
        await asyncio.sleep(0.1)
        
        def play_audio_sync():
            """Synchronous audio playback function to run in background."""
            thread_id = threading.get_ident()
            try:
                result = subprocess.run(["afplay", audio_file_path], capture_output=True, text=True)
            except Exception:
                pass
            finally:
                _cleanup_thread(thread_id)
        
        playback_thread = threading.Thread(target=play_audio_sync, daemon=True)
        thread_id = id(playback_thread)
        
        with _threads_lock:
            _active_threads[thread_id] = playback_thread
        
        playback_thread.start()
        
        engine_name = "macOS Say" if _tts_engine == "say" else "Chatterbox TTS"
        await ctx.info(f"✅ Speech generated with {engine_name} and playback started for: '{text[:50]}{'...' if len(text) > 50 else ''}'")
        
        # Extract resource ID from file path for response
        resource_id = f"chatterbox://audio/{Path(audio_file_path).stem}"
        
        return EmbeddedResource(
            type="resource",
            resource=BlobResourceContents(
                uri=AnyUrl(resource_id),
                blob=base64.b64encode(audio_data).decode(),
                mimeType="audio/wav"
            )
        )
        
    except Exception as e:
        await ctx.error(f"Failed to generate speech: {str(e)}")
        error_text = f"❌ Error generating speech: {str(e)}"
        return EmbeddedResource(
            type="resource",
            resource=TextResourceContents(
                uri=AnyUrl("chatterbox://error"),
                text=error_text,
                mimeType="text/plain"
            )
        )


@mcp.resource("chatterbox://model-info")
def get_model_info() -> str:
    """Get information about the TTS system."""
    global _model
    
    # Ensure audio storage directory is initialized
    if _audio_storage_dir is None:
        _initialize_audio_storage_dir()
    
    device_info = "mps" if torch.backends.mps.is_available() else "cpu"
    if torch.cuda.is_available():
        device_info = "cuda"
    
    model_status = "loaded" if _model is not None else "not loaded"
    say_available = "✅ Available" if _check_say_availability() else "❌ Not available"
    
    with _audio_files_lock:
        audio_files_count = len(_generated_audio_files)
    
    with _threads_lock:
        active_threads_count = len(_active_threads)
    
    # Audio prompt status
    audio_prompt_status = "❌ None"
    if _audio_prompt_path:
        prompt_file = Path(_audio_prompt_path)
        if prompt_file.exists():
            audio_prompt_status = f"✅ {prompt_file.name}"
        else:
            audio_prompt_status = f"⚠️ Missing: {prompt_file.name}"
    
    return f"""Chatterbox TTS Server Status

Current TTS Engine: {_tts_engine.upper()}
macOS 'say' command: {say_available}
Chatterbox model: {model_status}
PyTorch device: {device_info}
Audio prompt: {audio_prompt_status}
Audio storage: {_audio_storage_dir}
Audio files cached: {audio_files_count}
Active playback threads: {active_threads_count}
Audio TTL: {_audio_ttl_hours} hour{'s' if _audio_ttl_hours != 1 else ''}

Available engines:
- chatterbox: High-quality neural TTS with expressive controls
- say: macOS built-in text-to-speech (fast, system voices)

Voice Cloning:
- Audio prompt support: {'✅ Enabled' if _audio_prompt_path else '❌ Disabled'}
- Current prompt file: {Path(_audio_prompt_path).name if _audio_prompt_path else 'None configured'}
"""


@mcp.tool()
async def list_audio_resources(ctx: Context) -> str:
    """List all available audio resources with their metadata."""
    with _audio_files_lock:
        if not _generated_audio_files:
            return "No audio files are currently available."
        
        resource_list = []
        current_time = time.time()
        
        for resource_id, info in _generated_audio_files.items():
            age_minutes = int((current_time - info["created_at"]) / 60)
            age_str = f"{age_minutes}m ago" if age_minutes < 60 else f"{age_minutes // 60}h {age_minutes % 60}m ago"
            
            # Truncate text for display
            display_text = info["text"][:50]
            if len(info["text"]) > 50:
                display_text += "..."
            
            engine = info.get("engine", "unknown")
            resource_list.append(
                f"• {resource_id.replace('chatterbox://audio/', '')}\n"
                f"  Text: \"{display_text}\"\n"
                f"  Engine: {engine}, Created: {age_str}\n"
                f"  Settings: exaggeration={info['exaggeration']}, cfg_weight={info['cfg_weight']}"
            )
        
        return f"Available Audio Resources ({len(_generated_audio_files)}):\n\n" + "\n\n".join(resource_list)


@mcp.resource("chatterbox://audio-files")
def get_audio_files_list() -> str:
    """Get a list of all audio files as a resource."""
    with _audio_files_lock:
        if not _generated_audio_files:
            return "No audio files are currently available."
        
        file_list = []
        current_time = time.time()
        
        for resource_id, info in _generated_audio_files.items():
            age_hours = (current_time - info["created_at"]) / 3600
            file_list.append({
                "resource_id": resource_id,
                "text": info["text"],
                "engine": info.get("engine", "unknown"),
                "age_hours": round(age_hours, 2),
                "exaggeration": info["exaggeration"],
                "cfg_weight": info["cfg_weight"]
            })
        
        return str(file_list)


@mcp.prompt()
def welcome() -> str:
    """A welcome prompt for the Chatterbox TTS server."""
    engine_info = f"Current TTS engine: {_tts_engine.upper()}"
    if _tts_engine == "say":
        engine_info += f" ({'✅ Available' if _check_say_availability() else '❌ Not available'})"
    
    return f"""Welcome to Chatterbox TTS! 🎤

{engine_info}

Available tools:
- Tool: 'speak_text' - Generate and play speech from text
- Tool: 'list_audio_resources' - View all generated audio files

Available resources:
- Resource: 'chatterbox://model-info' - TTS system information
- Resource: 'chatterbox://audio-files' - List of audio files
- Resource: 'chatterbox://audio/{{resource_id}}' - Individual audio files

Usage:
- Call the 'speak_text' tool with text to generate and play speech
- Access audio files through their resource IDs for replay
- Use exaggeration (0.0-1.0) and cfg_weight (0.0-1.0) to control speech style
"""

# prompt for a spoken daily engaging haiku
@mcp.prompt()
def daily_haiku() -> str:
    """A prompt for generating a daily haiku to be spoken."""
    return """Slowly speak a short, engaging haiku that captures the essence of the day and the open VS Code workspace. The haiku should be creative and imaginative."""

# prompt for a friendly roast of the current code
@mcp.prompt()
def code_roast() -> str:
    """A prompt for generating a friendly roast of the current code in the workspace."""
    return """Take a look at the current code and give it a friendly, good-natured roast! Point out any quirky patterns, overly complex solutions, or amusing coding choices you notice. Keep it lighthearted and constructive - we're here to laugh WITH the code, not AT it. End with a compliment about what the code does well. Make it entertaining and speak it with personality and flair in under 50 words!"""


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Chatterbox TTS MCP Server")
    parser.add_argument(
        "--audio-dir",
        type=str,
        help="Directory to store audio files (default: ~/.chatterbox/audio, can also use CHATTERBOX_AUDIO_DIR env var)"
    )
    parser.add_argument(
        "--auto-load-model",
        action="store_true",
        help="Automatically load the TTS model when the server starts (default: load on first use)"
    )
    parser.add_argument(
        "--audio-ttl-hours",
        type=int,
        help="Time to live for audio files in hours (default: 1, can also use CHATTERBOX_AUDIO_TTL_HOURS env var)"
    )
    parser.add_argument(
        "--tts-engine",
        type=str,
        choices=["chatterbox", "say"],
        help="TTS engine to use: 'chatterbox' for neural TTS, 'say' for macOS built-in (default: chatterbox, can also use CHATTERBOX_TTS_ENGINE env var)"
    )
    parser.add_argument(
        "--audio-prompt-path",
        type=str,
        help="Path to audio file to use as voice prompt for voice cloning (only supported with chatterbox engine)"
    )
    args = parser.parse_args()
    
    # Load configuration from command line arguments and environment variables
    _load_configuration(args)
    
    # Initialize audio storage directory with configured path
    audio_dir = _initialize_audio_storage_dir(args.audio_dir)
    print(f"📂 Audio storage directory: {audio_dir}")
    print(f"⏰ Audio file TTL: {_audio_ttl_hours} hour{'s' if _audio_ttl_hours != 1 else ''}")
    print(f"🎤 TTS Engine: {_tts_engine.upper()}")
    
    # Validate audio prompt path if provided
    if _audio_prompt_path:
        audio_prompt_path = Path(_audio_prompt_path).expanduser().resolve()
        if audio_prompt_path.exists() and audio_prompt_path.is_file():
            print(f"🎵 Audio prompt file: {audio_prompt_path}")
            # Update global variable with resolved path
            _audio_prompt_path = str(audio_prompt_path)
        else:
            print(f"⚠️  Audio prompt file not found: {audio_prompt_path}")
            print("   Voice cloning will be disabled")
            _audio_prompt_path = None
    
    # Check engine availability
    if _tts_engine == "say":
        if _check_say_availability():
            print("✅ macOS 'say' command is available")
        else:
            print("❌ macOS 'say' command not available, will fall back to Chatterbox TTS")
    
    # Load existing audio files on startup
    _load_existing_audio_files()
    
    # Auto-load model if requested (only needed for Chatterbox TTS)
    if _auto_load_model and _tts_engine == "chatterbox":
        print("🔄 Auto-loading Chatterbox TTS model at startup...")
        
        def preload_model():
            try:
                print("ℹ️  Loading Chatterbox TTS model...")
                print("📊 Initializing PyTorch device...")
                
                device = _setup_torch_device()
                print(f"📱 Using device: {device}")
                
                print("📊 Loading model weights...")
                global _model
                _model = ChatterboxTTS.from_pretrained(device=device)
                
                print("✅ TTS model preloaded successfully!")
            except Exception as e:
                print(f"❌ Failed to preload model: {e}")
                print("ℹ️  Model will be loaded on first use instead")
        
        preload_model()
    elif _auto_load_model and _tts_engine == "say":
        print("ℹ️  Auto-load not needed for macOS 'say' engine")
    
    # Run the MCP server
    mcp.run()
