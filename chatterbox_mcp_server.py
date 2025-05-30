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
from chatterbox.tts import ChatterboxTTS
from mcp.types import (
    ToolAnnotations,
    SamplingMessage,
    TextContent,
    EmbeddedResource,
    BlobResourceContents,
    TextResourceContents
)
from pydantic import AnyUrl
import base64


# Global model instance - will be loaded on first use
_model: Optional[ChatterboxTTS] = None
_model_loading_lock = asyncio.Lock()

# Global dictionary to track generated audio files
_generated_audio_files: Dict[str, Dict] = {}
_audio_files_lock = threading.RLock()

# Track active background threads for cleanup
_active_threads: Dict[int, threading.Thread] = {}
_threads_lock = threading.Lock()

# Audio storage directory - will be initialized based on configuration
_audio_storage_dir: Optional[Path] = None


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


async def _get_model(ctx: Context) -> ChatterboxTTS:
    """Get the initialized TTS model, loading it if necessary with progress updates."""
    global _model
    
    async with _model_loading_lock:
        if _model is not None:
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
                    content=TextContent(type="text", text=sampling_prompt)
                )
            ],
            max_tokens=50,
            temperature=0.7,
        )

        # Extract the generated identifier
        if result.content.type == "text":
            generated_id = result.content.text.strip().lower()
            # Clean up the generated ID to ensure it's URL-friendly
            generated_id = re.sub(r'[^a-zA-Z0-9\-]', '', generated_id)
            generated_id = re.sub(r'-+', '-', generated_id)  # Remove multiple consecutive hyphens
            generated_id = generated_id.strip('-')  # Remove leading/trailing hyphens
            
            if generated_id and len(generated_id) > 2:
                # Add a short hash for uniqueness
                content_hash = hashlib.md5(f"{text}_{time.time()}".encode()).hexdigest()[:6]
                return f"chatterbox://audio/{generated_id}_{content_hash}"
        
        # Fall back to original method if sampling fails or produces invalid results
        await ctx.warning("LLM sampling failed or produced invalid ID, falling back to hash-based generation")
        
    except Exception as e:
        # Fall back to original method if sampling fails
        await ctx.warning(f"LLM sampling failed ({str(e)}), falling back to hash-based generation")
    
    # Fallback: Create a hash based on text content and current timestamp for uniqueness
    content_hash = hashlib.md5(f"{text}_{time.time()}".encode()).hexdigest()[:8]
    # Extract first few words for readability
    words = text.split()[:3]
    clean_words = []
    for w in words:
        clean_word = re.sub(r'[^a-zA-Z0-9]', '', w.lower())
        if clean_word:
            clean_words.append(clean_word)
    
    text_part = "_".join(clean_words)[:20]
    if text_part:
        return f"chatterbox://audio/{text_part}_{content_hash}"
    else:
        return f"chatterbox://audio/{content_hash}"


def _store_audio_file(resource_id: str, file_path: str, text: str, exaggeration: float, cfg_weight: float):
    """Store information about a generated audio file."""
    global _generated_audio_files
    with _audio_files_lock:
        _generated_audio_files[resource_id] = {
            'file_path': file_path,
            'text': text,
            'exaggeration': exaggeration,
            'cfg_weight': cfg_weight,
            'timestamp': time.time()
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
    max_age_seconds = 24 * 3600  # 24 hours
    
    loaded_count = 0
    cleaned_count = 0
    
    with _audio_files_lock:
        for audio_file in _audio_storage_dir.glob("*.wav"):
            try:
                # Check file age
                file_age = current_time - audio_file.stat().st_mtime
                
                if file_age > max_age_seconds:
                    # File is too old, remove it
                    audio_file.unlink()
                    cleaned_count += 1
                    continue
                
                # Try to reconstruct resource ID from filename
                filename_base = audio_file.stem
                resource_id = f"chatterbox://audio/{filename_base}"
                
                # Store minimal info for existing files (we don't have original metadata)
                _generated_audio_files[resource_id] = {
                    'file_path': str(audio_file),
                    'text': '[Previously generated]',
                    'exaggeration': 0.5,  # Default values
                    'cfg_weight': 0.5,
                    'timestamp': audio_file.stat().st_mtime
                }
                loaded_count += 1
                
            except Exception:
                # If there's any error with a file, skip it
                pass
    
    if loaded_count > 0 or cleaned_count > 0:
        print(f"🔄 Startup: Loaded {loaded_count} existing audio files, cleaned {cleaned_count} expired files")


def _cleanup_old_audio_files(max_age_hours: int = 24):
    """Clean up audio files older than the specified number of hours."""
    global _generated_audio_files
    
    current_time = time.time()
    max_age_seconds = max_age_hours * 3600
    
    to_remove = []
    
    with _audio_files_lock:
        for resource_id, info in _generated_audio_files.items():
            if current_time - info['timestamp'] > max_age_seconds:
                # Remove the file if it exists
                try:
                    if os.path.exists(info['file_path']):
                        os.unlink(info['file_path'])
                except Exception:
                    pass
                to_remove.append(resource_id)
        
        for resource_id in to_remove:
            del _generated_audio_files[resource_id]
    
    return len(to_remove)


def _cleanup_thread(thread_id: int):
    """Remove completed thread from tracking."""
    with _threads_lock:
        _active_threads.pop(thread_id, None)


def _cleanup_all_resources():
    """Clean up all resources on shutdown."""
    with _audio_files_lock:
        for info in _generated_audio_files.values():
            try:
                if os.path.exists(info['file_path']):
                    os.unlink(info['file_path'])
            except Exception:
                pass
        _generated_audio_files.clear()
    
    with _threads_lock:
        threads_to_wait = list(_active_threads.values())
    
    for thread in threads_to_wait:
        if thread.is_alive():
            thread.join(timeout=2.0)


# Register cleanup function to run on exit
atexit.register(_cleanup_all_resources)


# Create the MCP server
mcp = FastMCP("Chatterbox TTS", version="1.0.0", description="A TTS server that generates speech from text and plays it automatically.")

@mcp.resource("chatterbox://audio/{resource_id}", mime_type="audio/wav")
def get_audio_file(resource_id: str) -> bytes:
    """Get the audio file data for a generated speech resource."""
    full_resource_id = f"chatterbox://audio/{resource_id}"
    
    with _audio_files_lock:
        if full_resource_id not in _generated_audio_files:
            raise ValueError(f"Audio resource {resource_id} not found")
        
        file_info = _generated_audio_files[full_resource_id]
        file_path = file_info['file_path']
    
    if not os.path.exists(file_path):
        raise ValueError(f"Audio file {file_path} no longer exists")
    
    with open(file_path, 'rb') as f:
        return f.read()

# Add completion support for audio resources
@mcp._mcp_server.completion()
async def handle_completion(ref, argument):
    """Handle completion requests for resources and prompts."""
    from mcp.types import ResourceReference, Completion
    
    # Check if this is a completion request for our audio resource template
    if isinstance(ref, ResourceReference):
        uri_template = ref.uri
        if uri_template and "chatterbox://audio/" in str(uri_template):
            available_ids = []
            with _audio_files_lock:
                for resource_id in _generated_audio_files.keys():
                    if resource_id.startswith("chatterbox://audio/"):
                        audio_id = resource_id.replace("chatterbox://audio/", "")
                        available_ids.append(audio_id)
            
            if available_ids:
                return Completion(
                    values=available_ids,
                    total=len(available_ids),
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
        
        model = await _get_model(ctx)
        
        await ctx.info(f"🎤 Generating speech for: '{text[:50]}{'...' if len(text) > 50 else ''}'")
        
        await ctx.report_progress(0.0, 1.0, "Starting speech generation...")
        await asyncio.sleep(0.1)
        
        # Generate the audio
        wav = model.generate(
            text,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight
        )
        
        await ctx.report_progress(0.7, 1.0, "Speech generated...")
        
        resource_id = await _generate_audio_resource_id(text, ctx)
        
        # Create persistent audio file instead of temporary file
        audio_file_path = _create_audio_file_path(resource_id)
        
        ta.save(audio_file_path, wav, model.sr)
        await ctx.info(f"💾 Audio saved to persistent file: {Path(audio_file_path).name}")
        
        _store_audio_file(resource_id, audio_file_path, text, exaggeration, cfg_weight)
        await ctx.info(f"🔗 Audio resource available at: {resource_id}")
        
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
        
        await ctx.info(f"✅ Speech generated and playback started for: '{text[:50]}{'...' if len(text) > 50 else ''}'")
        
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
    """Get information about the Chatterbox TTS model."""
    global _model
    
    # Ensure audio storage directory is initialized
    if _audio_storage_dir is None:
        _initialize_audio_storage_dir()
    
    device_info = "mps" if torch.backends.mps.is_available() else "cpu"
    if torch.cuda.is_available():
        device_info = "cuda"
    
    model_status = "loaded" if _model is not None else "not loaded"
    
    with _audio_files_lock:
        audio_files_count = len(_generated_audio_files)
    
    with _threads_lock:
        active_threads_count = len(_active_threads)
    
    return f"""Chatterbox TTS Model Information:
- Model Status: {model_status}
- Preferred Device: {device_info}
- MPS Available: {torch.backends.mps.is_available()}
- CUDA Available: {torch.cuda.is_available()}
- Generated Audio Files: {audio_files_count}
- Active Background Threads: {active_threads_count}
- Audio Storage Directory: {_audio_storage_dir}

Available Features:
- Tool: 'speak_text' - Generate and play speech from text
- Prompt: 'welcome' - A welcome prompt for demonstration
- Prompt: 'daily_haiku' - Generate a spoken daily engaging haiku
- Resource: 'chatterbox://model-info' - This information
- Resource: 'chatterbox://audio-files' - List of generated audio files
- Dynamic Resources: 'chatterbox://audio/{{resource_id}}' - Access generated audio files

Usage:
- Call the 'speak_text' tool with text to generate and play speech
- Optional parameters: exaggeration (0.0-1.0), cfg_weight (0.0-1.0)
- Use the 'welcome' or 'daily_haiku' prompts for examples and getting started
- The model loads automatically on first use with progress notifications
- Each speech generation creates a unique audio resource that can be accessed later
- Audio files are stored persistently for 24 hours before automatic cleanup
- All resources are properly cleaned up on exit
"""


@mcp.tool()
async def list_audio_resources(ctx: Context) -> str:
    """List all currently available audio resources."""
    global _generated_audio_files
    
    # Ensure audio storage directory is initialized
    if _audio_storage_dir is None:
        _initialize_audio_storage_dir()
    
    with _audio_files_lock:
        if not _generated_audio_files:
            return "No audio resources are currently available."
        
        resource_list = []
        for resource_id, info in _generated_audio_files.items():
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(info['timestamp']))
            
            display_text = info['text'][:60] + ('...' if len(info['text']) > 60 else '')
            
            resource_list.append(f"""
• Resource: {resource_id}
  Text: "{display_text}"
  Created: {timestamp}
  Parameters: exaggeration={info['exaggeration']}, cfg_weight={info['cfg_weight']}
""")
        
        total_count = len(_generated_audio_files)
    
    return f"""📁 Available Audio Resources ({total_count} total):
{''.join(resource_list)}

💡 Access any audio file using its resource ID in the MCP client.
🗑️ Audio files are stored persistently and cleaned up after 24 hours.
📂 Storage location: {_audio_storage_dir}
"""


@mcp.resource("chatterbox://audio-files")
def get_audio_files_list() -> str:
    """Get a list of all generated audio files."""
    global _generated_audio_files
    
    with _audio_files_lock:
        if not _generated_audio_files:
            return "No audio files have been generated yet."
        
        file_list = []
        for resource_id, info in _generated_audio_files.items():
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(info['timestamp']))
            
            display_text = info['text'][:60] + ('...' if len(info['text']) > 60 else '')
            
            file_list.append(f"""
Resource ID: {resource_id}
Text: "{display_text}"
Generated: {timestamp}
Parameters: exaggeration={info['exaggeration']}, cfg_weight={info['cfg_weight']}
File: {info['file_path']}
""")
        
        total_count = len(_generated_audio_files)
    
    return f"""Generated Audio Files ({total_count} total):
{''.join(file_list)}

Note: Access any audio file using its resource ID via the chatterbox://audio/{{resource_id}} resource.
"""


@mcp.prompt()
def welcome() -> str:
    """A welcome prompt that demonstrates how to use the Chatterbox MCP server."""
    return """Speak a creative and excited short welcome from the Chatterbox MCP server!"""

# prompt for a spoken daily engaging haiku
@mcp.prompt()
def daily_haiku() -> str:
    """A prompt for generating a spoken daily engaging haiku."""
    return """Slowly speak a short, engaging haiku that captures the essence of the day and the open VS Code workspace. The haiku should be creative and imaginative."""


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Chatterbox TTS MCP Server")
    parser.add_argument(
        "--audio-dir",
        type=str,
        help="Directory to store audio files (default: ~/.chatterbox/audio, can also use CHATTERBOX_AUDIO_DIR env var)"
    )
    args = parser.parse_args()
    
    # Initialize audio storage directory with configured path
    audio_dir = _initialize_audio_storage_dir(args.audio_dir)
    print(f"📂 Audio storage directory: {audio_dir}")
    
    # Load existing audio files on startup
    _load_existing_audio_files()
    
    # Run the MCP server
    mcp.run()
