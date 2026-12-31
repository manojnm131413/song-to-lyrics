from pathlib import Path
import gradio as gr
from faster_whisper import WhisperModel

print("Loading AI model... Please wait.")

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def generate_lyrics(audio_file, language):

    if audio_file is None:
        raise gr.Error("Please upload a song first!")

    selected_language = None

    if language != "Auto Detect":
        selected_language = language

    segments, info = model.transcribe(
        audio_file,
        task="transcribe",
        language=selected_language,
        beam_size=5
    )

    lyrics = []

    for segment in segments:
        text = segment.text.strip()

        if text:
            lyrics.append(text)

    final_text = "\n".join(lyrics)

    if not final_text:
        final_text = "No clear lyrics detected."

    output_file = OUTPUT_DIR / "my_lyrics.txt"

    output_file.write_text(
        final_text,
        encoding="utf-8"
    )

    detected_language = info.language

    return final_text, detected_language, str(output_file)


with gr.Blocks(
    theme=gr.themes.Soft(),
    title="Song To Lyrics"
) as app:

    gr.Markdown("# SONG TO LYRICS 🎵")

    gr.Markdown(
        "Upload your song and generate its transcript."
    )

    audio = gr.Audio(
        label="Upload Your Song",
        type="filepath",
        sources=["upload"]
    )

    language = gr.Dropdown(
        choices=[
            "Auto Detect",
            "en",
            "hi",
            "kn",
            "ta",
            "te",
            "ml",
            "mr",
            "bn",
            "ur"
        ],
        value="Auto Detect",
        label="Select Language"
    )

    generate = gr.Button(
        "GENERATE LYRICS",
        variant="primary"
    )

    result = gr.Textbox(
        label="YOUR LYRICS",
        lines=15
    )

    detected = gr.Textbox(
        label="Detected Language"
    )

    download = gr.File(
        label="Download Lyrics"
    )

    generate.click(
        fn=generate_lyrics,
        inputs=[audio, language],
        outputs=[result, detected, download]
    )


if __name__ == "__main__":
    app.launch()