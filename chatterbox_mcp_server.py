#!/usr/bin/env python3
"""
Chatterbox TTS MCP Server

A simplified Model Context Protocol server that generates speech from text and plays it automatically.
Uses temporary files and provides progress notifications to keep users informed.
"""

import asyncio
import os
import subprocess
import tempfile
from typing import Optional

import torch
import torchaudio as ta
from mcp.server.fastmcp import FastMCP, Context
from chatterbox.tts import ChatterboxTTS
from mcp.types import (
    ToolAnnotations
)


# Global model instance - will be loaded on first use
_model: Optional[ChatterboxTTS] = None
_model_loading = False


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
    global _model, _model_loading
    
    if _model is not None:
        return _model
    
    if _model_loading:
        await ctx.info("Model is already being loaded, please wait...")
        # Wait for model to be loaded by another request
        while _model is None and _model_loading:
            await asyncio.sleep(0.5)
        if _model is not None:
            return _model
        else:
            raise RuntimeError("Model failed to load")
    
    _model_loading = True
    try:
        await ctx.info("🔄 Loading Chatterbox TTS model...")
        await ctx.report_progress(0.0, 1.0, "Initializing PyTorch device...")
        
        device = _setup_torch_device()
        await ctx.info(f"📱 Using device: {device}")
        
        await ctx.report_progress(0.2, 1.0, "Loading model weights...")
        _model = ChatterboxTTS.from_pretrained(device=device)
        
        await ctx.report_progress(1.0, 1.0, "Model loaded successfully!")
        await ctx.info("✅ Chatterbox TTS model ready!")
        
        return _model
    finally:
        _model_loading = False


# Create the MCP server
mcp = FastMCP("Chatterbox TTS", version="1.0.0", description="A TTS server that generates speech from text and plays it automatically.")

@mcp.tool(description="Speak the provided text back to the user using TTS. Use this tool when the user asks you to speak or say something.", annotations=ToolAnnotations(title="Text to Speech", readOnlyHint=True))
async def speak_text(
    text: str,
    ctx: Context,
    exaggeration: float = 0.5,
    cfg_weight: float = 0.5
) -> str:
    """
    Generate speech from text and play it automatically using a temporary file.
    
    Args:
        text: The text to convert to speech
        exaggeration: Controls expressiveness (0.0 to 1.0, default 0.5)
        cfg_weight: Controls classifier-free guidance (0.0 to 1.0, default 0.5)
    
    Returns:
        Status message about the speech generation and playback
    """
    try:
        # Get the model (with progress notifications)
        model = await _get_model(ctx)
        
        await ctx.info(f"🎤 Generating speech for: '{text[:50]}{'...' if len(text) > 50 else ''}'")
        await ctx.report_progress(0.0, 1.0, "Starting speech generation...")
        
        # Generate the audio
        wav = model.generate(
            text,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight
        )
        
        await ctx.report_progress(0.7, 1.0, "Speech generated...")
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
            tmp_path = tmp_file.name
        
        try:
            # Save the audio file
            ta.save(tmp_path, wav, model.sr)
            await ctx.info(f"💾 Audio saved to temporary file")
            
            await ctx.report_progress(0.9, 1.0, "Playing speech audio...")
            
            # Play the audio file on macOS
            result = subprocess.run(["afplay", tmp_path], capture_output=True, text=True)
            
            if result.returncode == 0:
                return f"✅ Successfully generated and played speech"
            else:
                await ctx.warning(f"Speech audio generation succeeded but playback failed: {result.stderr}")
                return f"⚠️ Speech generated successfully but playback failed: {result.stderr}"
                
        finally:
            # Clean up temporary file
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                    await ctx.debug("🗑️ Temporary file cleaned up")
            except Exception as cleanup_error:
                await ctx.warning(f"Failed to clean up temporary file: {cleanup_error}")
        
    except Exception as e:
        await ctx.error(f"Failed to generate speech: {str(e)}")
        return f"❌ Error generating speech: {str(e)}"


@mcp.resource("chatterbox://model-info")
def get_model_info() -> str:
    """Get information about the Chatterbox TTS model."""
    global _model
    
    device_info = "mps" if torch.backends.mps.is_available() else "cpu"
    if torch.cuda.is_available():
        device_info = "cuda"
    
    model_status = "loaded" if _model is not None else "not loaded"
    
    return f"""Chatterbox TTS Model Information:
- Model Status: {model_status}
- Preferred Device: {device_info}
- MPS Available: {torch.backends.mps.is_available()}
- CUDA Available: {torch.cuda.is_available()}

Available Features:
- Tool: 'speak' - Generate and play speech from text
- Prompt: 'welcome_demo' - Example usage and welcome message
- Resource: 'chatterbox://model-info' - This information

Usage:
- Call the 'speak' tool with text to generate and play speech
- Optional parameters: exaggeration (0.0-1.0), cfg_weight (0.0-1.0)
- Use the 'welcome_demo' prompt for examples and getting started
- The model loads automatically on first use with progress notifications
"""


@mcp.prompt()
def welcome() -> str:
    """A welcome prompt that demonstrates how to use the Chatterbox TTS server."""
    return """Speak a creative and excited short welcome from the Chatterbox TTS server!"""

# prompt for a spoken daily engaging haiku
@mcp.prompt()
def daily_haiku() -> str:
    """A prompt for generating a spoken daily engaging haiku."""
    return """Slowly speak a short, engaging haiku that captures the essence of the day and the open VS Code workspace. The haiku should be creative and imaginative."""


if __name__ == "__main__":
    # Run the MCP server
    mcp.run()
