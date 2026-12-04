#!/usr/bin/env python3
"""Simple Gradio UI for detecting road objects from an image URL."""

import gradio as gr

from detect_from_url import detect_from_url

EXAMPLE_URL = (
    "https://images.pexels.com/photos/6748777/pexels-photo-6748777.jpeg"
    "?cs=srgb&dl=pexels-bas-geerlings-6748777.jpg&fm=jpg"
)


def run_detection(url: str, conf: float):
    if not url or not url.strip():
        return None, [], "Please enter an image URL."

    try:
        annotated, detections, saved_path = detect_from_url(
            url.strip(),
            conf=float(conf),
        )
    except Exception as exc:
        return None, [], f"**Error:** {exc}"

    rows = []
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        rows.append([
            det["class_name"],
            f"{det['confidence'] * 100:.1f}%",
            f"({x1:.0f}, {y1:.0f}) - ({x2:.0f}, {y2:.0f})",
        ])

    status = (
        f"Saved annotated image to `{saved_path}`. "
        f"Detected **{len(detections)}** box(es)."
    )
    return annotated, rows, status


with gr.Blocks(title="Road Object Detector") as demo:
    gr.Markdown(
        "# Road Object Detector\n"
        "Paste an image URL. The app downloads it with browser headers, runs "
        "`road_detector.pt`, and draws boxes for speed bumps, traffic lights, "
        "and zebra crossings."
    )

    with gr.Row():
        with gr.Column(scale=1):
            url_input = gr.Textbox(
                label="Image URL",
                placeholder="https://example.com/road.jpg",
                lines=2,
            )
            conf_slider = gr.Slider(
                minimum=0.05,
                maximum=0.95,
                value=0.25,
                step=0.05,
                label="Confidence threshold",
            )
            detect_button = gr.Button("Detect", variant="primary")
            status_output = gr.Markdown()

        with gr.Column(scale=1):
            image_output = gr.Image(
                type="pil",
                label="Annotated image",
            )
            table_output = gr.Dataframe(
                headers=["Class", "Confidence", "Box"],
                datatype=["str", "str", "str"],
                interactive=False,
                label="Detections",
            )

    detect_button.click(
        fn=run_detection,
        inputs=[url_input, conf_slider],
        outputs=[image_output, table_output, status_output],
    )
    url_input.submit(
        fn=run_detection,
        inputs=[url_input, conf_slider],
        outputs=[image_output, table_output, status_output],
    )

    gr.Examples(
        examples=[[EXAMPLE_URL, 0.25]],
        inputs=[url_input, conf_slider],
        label="Example",
    )


if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
