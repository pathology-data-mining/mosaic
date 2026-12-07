"""My Files and My Results tabs for HuggingFace Spaces user storage.

This module provides UI components for browsing and managing user-uploaded
slides and analysis results in ephemeral storage.
"""

from typing import Optional

import gradio as gr
import pandas as pd
from loguru import logger

from mosaic.hardware import IS_HF_SPACES
from mosaic.settings import PALADIN_WEIGHTS_LABELS
from mosaic.user_storage import (
    list_user_slides,
    get_storage_usage,
    delete_user_slide,
    find_slide_by_name,
    get_slide_download_path,
    DEFAULT_QUOTA_BYTES,
)
from mosaic.user_results import (
    list_user_results,
    load_analysis_results,
    delete_analysis_results,
    create_results_zip,
)

# Local debug username for non-HF Spaces environments
LOCAL_DEBUG_USERNAME = "local_user"


# Deleting can't be undone, so the browser asks first. If the user cancels,
# the handler receives this instead of the ID and deletes nothing.
DELETE_CANCELLED = "__delete_cancelled__"


def _confirm_js(message: str) -> str:
    """js= for a delete button: confirm, else replace the ID with a sentinel."""
    return (
        f"(item_id, ...rest) => confirm({message!r}) "
        f"? [item_id, ...rest] : ['{DELETE_CANCELLED}', ...rest]"
    )


def _delete_feedback(message: str, ok: bool = True):
    """Report a delete outcome as a toast as well as in the status box.

    The table refresh chained after every delete hides the status box, so
    on its own the message would vanish immediately.
    """
    (gr.Info if ok else gr.Warning)(message)
    return gr.Textbox(value=message, visible=True)


def _get_username(
    request: gr.Request = None, profile=None, session_id: str = ""
) -> tuple[str, bool]:
    """Get username for storage operations.

    On HF Spaces with Docker SDK the HF proxy strips custom cookies and
    forges the Starlette session so ``gr.OAuthProfile`` always returns the
    Space owner's identity.  The only trustworthy channel is the session ID
    stored in the browser's ``localStorage`` and passed via Gradio inputs.

    Args:
        request: Gradio request (auto-injected).
        profile: OAuthProfile (auto-injected, **unreliable on HF Spaces**).
        session_id: Server-side session ID from localStorage (reliable).

    Returns:
        Tuple of (username, is_local_mode)
        - In HF Spaces: (username, False) if session_id is valid
        - Locally: (LOCAL_DEBUG_USERNAME, True)
        - HF Spaces not logged in: (None, False)
    """
    if IS_HF_SPACES:
        # Look up user by session ID passed from localStorage via Gradio js=
        if session_id:
            try:
                from mosaic.ui.oauth import get_user_by_session_id

                userinfo = get_user_by_session_id(session_id)
                if userinfo:
                    username = userinfo.get("preferred_username")
                    if username:
                        return (username, False)
            except Exception:
                pass

        # Do NOT fall back to OAuthProfile — it always returns the Space
        # owner's identity on Docker SDK Spaces.
        return (None, False)
    else:
        # Local mode - use debug username
        return (LOCAL_DEBUG_USERNAME, True)


def create_my_files_tab(session_id_component=None):
    """Create the My Files tab UI for managing uploaded slides.

    Args:
        session_id_component: Hidden gr.Textbox carrying the localStorage
            session ID.  Passed as input to event handlers so that
            ``_get_username`` can resolve the visitor's identity on HF Spaces.

    Returns:
        Dictionary of UI components for event handlers
    """
    with gr.Column():
        gr.Markdown("### My Uploaded Files")
        gr.Markdown(
            "View and manage your uploaded slides. Files are stored temporarily "
            "and cleared when the instance restarts."
        )

        # Storage usage indicator
        storage_usage_md = gr.Markdown("**Storage:** Loading...")

        # Files table
        files_table = gr.Dataframe(
            headers=["Slide ID", "Filename", "Size (MB)", "Upload Date", "# Analyses"],
            datatype=["str", "str", "number", "str", "number"],
            label="Uploaded Slides",
            interactive=False,
            column_widths=["3fr", "3fr", "1fr", "2fr", "1fr"],
        )

        # Action buttons
        with gr.Row():
            refresh_files_btn = gr.Button("Refresh", variant="secondary")
            selected_slide_id = gr.Textbox(
                label="Selected Slide ID",
                placeholder="Click a row in the table to select a slide",
            )

        with gr.Row():
            download_slide_btn = gr.Button("Download Original", variant="secondary")
            delete_slide_btn = gr.Button("Delete Slide", variant="stop")

        # Status messages
        file_action_status = gr.Textbox(
            label="Status",
            interactive=False,
            visible=False,
        )

        # Download output
        slide_download_file = gr.File(label="Download", visible=False)

        def load_files(
            session_id: str = "",
            request: gr.Request = None,
            profile: Optional[gr.OAuthProfile] = None,
        ):
            """Load user's uploaded files."""
            username, is_local = _get_username(request, profile, session_id)

            if not username:
                return (
                    "**Storage:** Not logged in (login required on HF Spaces)",
                    [],
                    gr.Textbox(visible=False),
                    gr.File(visible=False),
                )

            try:
                # Add debug indicator for local mode
                mode_indicator = " 🔧 **[Local Debug Mode]**" if is_local else ""

                # Get storage usage
                usage = get_storage_usage(username)
                quota_gb = usage.quota_bytes / (1024**3)
                used_gb = usage.total_bytes / (1024**3)
                percent = (
                    (usage.total_bytes / usage.quota_bytes * 100)
                    if usage.quota_bytes > 0
                    else 0
                )

                storage_md = (
                    f"**Storage:** {used_gb:.2f} GB / {quota_gb:.0f} GB ({percent:.1f}%) | "
                    f"{usage.file_count} files{mode_indicator}"
                )

                if percent > 80:
                    storage_md += " ⚠️ **Nearly full!**"

                # Get files list
                slides = list_user_slides(username)

                if not slides:
                    return (
                        storage_md,
                        [],
                        gr.Textbox(visible=False),
                        gr.File(visible=False),
                    )

                # Count each slide's results from one listing (listing per
                # slide re-read every result once per slide)
                from collections import Counter

                from mosaic.user_results import list_user_results as list_results

                analyses = Counter(r.slide_id for r in list_results(username))
                files_data = []
                for slide in slides:
                    files_data.append(
                        [
                            slide.slide_id,
                            slide.original_filename,
                            round(slide.size_bytes / (1024**2), 2),  # Convert to MB
                            slide.upload_time[:19],  # Truncate to datetime
                            analyses[slide.slide_id],
                        ]
                    )

                return (
                    storage_md,
                    files_data,
                    gr.Textbox(visible=False),
                    gr.File(visible=False),
                )

            except Exception as e:
                logger.error(f"Failed to load user files: {e}")
                return (
                    "**Storage:** Error loading files",
                    [],
                    gr.Textbox(value=f"Error: {str(e)}", visible=True),
                    gr.File(visible=False),
                )

        def download_slide(
            slide_id_or_name,
            session_id: str = "",
            request: gr.Request = None,
            profile: Optional[gr.OAuthProfile] = None,
        ):
            """Download the original slide file."""
            username, _ = _get_username(request, profile, session_id)

            if not username or not slide_id_or_name:
                return gr.File(visible=False), gr.Textbox(
                    value="Not logged in or no slide selected", visible=True
                )

            try:
                # Resolve name/stem to UUID if needed
                resolved_id = find_slide_by_name(username, slide_id_or_name)
                if resolved_id is None:
                    return gr.File(visible=False), gr.Textbox(
                        value="Slide not found", visible=True
                    )

                slide_path = get_slide_download_path(username, resolved_id)

                if slide_path is None:
                    return gr.File(visible=False), gr.Textbox(
                        value="Slide not found", visible=True
                    )

                return gr.File(value=str(slide_path), visible=True), gr.Textbox(
                    value="Download ready", visible=True
                )

            except Exception as e:
                logger.error(f"Failed to download slide {slide_id_or_name}: {e}")
                return gr.File(visible=False), gr.Textbox(
                    value=f"Error: {str(e)}", visible=True
                )

        def delete_slide(
            slide_id_or_name,
            session_id: str = "",
            request: gr.Request = None,
            profile: Optional[gr.OAuthProfile] = None,
        ):
            """Delete a slide and all associated results."""
            if slide_id_or_name == DELETE_CANCELLED:
                return _delete_feedback("Deletion cancelled.")
            username, _ = _get_username(request, profile, session_id)

            if not username or not slide_id_or_name:
                return _delete_feedback("Not logged in or no slide selected", ok=False)

            try:
                # Resolve name/stem to UUID if needed
                resolved_id = find_slide_by_name(username, slide_id_or_name)
                if resolved_id is None:
                    return _delete_feedback("Slide not found", ok=False)

                success = delete_user_slide(username, resolved_id)

                if success:
                    return _delete_feedback(
                        f"Deleted slide '{slide_id_or_name}' and all associated results"
                    )
                else:
                    return _delete_feedback("Slide not found", ok=False)

            except Exception as e:
                logger.error(f"Failed to delete slide {slide_id_or_name}: {e}")
                return _delete_feedback(f"Error: {str(e)}", ok=False)

        # Build inputs lists — include session_id_component when provided
        # (HF Spaces) so _get_username can resolve the visitor's identity.
        _sid = [session_id_component] if session_id_component is not None else []

        # Wire up events
        refresh_files_btn.click(
            load_files,
            inputs=_sid or None,
            outputs=[
                storage_usage_md,
                files_table,
                file_action_status,
                slide_download_file,
            ],
        )

        download_slide_btn.click(
            download_slide,
            inputs=[selected_slide_id] + _sid,
            outputs=[slide_download_file, file_action_status],
        )

        delete_slide_btn.click(
            delete_slide,
            inputs=[selected_slide_id] + _sid,
            js=_confirm_js(
                "Delete this slide and all its saved results? This cannot be undone."
            ),
            outputs=[file_action_status],
        ).then(
            load_files,  # Refresh after delete
            inputs=_sid or None,
            outputs=[
                storage_usage_md,
                files_table,
                file_action_status,
                slide_download_file,
            ],
        )

        def on_file_row_select(evt: gr.SelectData, table_data):
            """Auto-fill slide ID when a row is clicked."""
            if table_data is not None and len(table_data) > 0:
                row = evt.index[0]
                return str(table_data.iloc[row, 0])  # Slide ID column
            return ""

        files_table.select(
            on_file_row_select,
            inputs=[files_table],
            outputs=[selected_slide_id],
        )

    return {
        "storage_usage": storage_usage_md,
        "files_table": files_table,
        "refresh_btn": refresh_files_btn,
        "load_files": load_files,
        "file_action_status": file_action_status,
        "slide_download_file": slide_download_file,
    }


def create_my_results_tab(session_id_component=None):
    """Create the My Results tab UI for browsing analysis results.

    Args:
        session_id_component: Hidden gr.Textbox carrying the localStorage
            session ID (see ``create_my_files_tab`` docstring).

    Returns:
        Dictionary of UI components for event handlers
    """
    with gr.Column():
        gr.Markdown("### My Analysis Results")
        gr.Markdown(
            "View and download results from previous analyses. "
            "Results are stored temporarily and cleared when the instance restarts."
        )

        # Results table
        results_table = gr.Dataframe(
            headers=["Analysis ID", "Slide Name", "Date", "Cancer Subtype", "Settings"],
            datatype=["str", "str", "str", "str", "str"],
            label="Analysis Results",
            interactive=False,
        )

        # Action buttons
        with gr.Row():
            refresh_results_btn = gr.Button("Refresh", variant="secondary")
            selected_analysis_id = gr.Textbox(
                label="Selected Analysis ID",
                placeholder="Click a row in the table to select a result",
            )

        with gr.Row():
            view_result_btn = gr.Button("View Details", variant="secondary")
            download_zip_btn = gr.Button("Download ZIP", variant="primary")
            delete_result_btn = gr.Button("Delete Result", variant="stop")

        # Status and download link right under the buttons (they used to sit
        # below the details, past a full-size mask image).
        result_action_status = gr.Textbox(
            label="Status", interactive=False, visible=False
        )
        result_download_file = gr.File(label="Download", visible=False)

        # Result detail section (hidden by default)
        with gr.Accordion("Result Details", open=False) as result_details:
            result_metadata_md = gr.Markdown("No result selected")
            result_mask_img = gr.Image(
                label="Tissue Segmentation Mask", visible=False, height=360
            )
            result_aeon_df = gr.Dataframe(
                label="Cancer Subtype Predictions", visible=False
            )
            result_paladin_df = gr.Dataframe(
                label="Biomarker Predictions", visible=False
            )

        def load_results(
            session_id: str = "",
            request: gr.Request = None,
            profile: Optional[gr.OAuthProfile] = None,
        ):
            """Load user's analysis results."""
            username, _ = _get_username(request, profile, session_id)

            if not username:
                return [], gr.Textbox(visible=False), gr.File(visible=False)

            try:
                results = list_user_results(username)

                if not results:
                    return [], gr.Textbox(visible=False), gr.File(visible=False)

                results_data = []
                for result in results:
                    # Format settings as short string
                    settings = result.settings
                    parts = [
                        settings.get("site_type", "N/A"),
                        settings.get("sex", "N/A"),
                        settings.get("seg_config"),
                        # Absent on results saved before the weights switch
                        PALADIN_WEIGHTS_LABELS.get(settings.get("paladin_weights")),
                    ]
                    settings_str = " | ".join(str(p) for p in parts if p)

                    results_data.append(
                        [
                            result.analysis_id,
                            result.slide_name,
                            result.timestamp[:19],  # Truncate to datetime
                            result.cancer_subtype or "Unknown",
                            settings_str,
                        ]
                    )

                return results_data, gr.Textbox(visible=False), gr.File(visible=False)

            except Exception as e:
                logger.error(f"Failed to load user results: {e}")
                return (
                    [],
                    gr.Textbox(value=f"Error: {str(e)}", visible=True),
                    gr.File(visible=False),
                )

        def view_result_details(
            analysis_id,
            session_id: str = "",
            request: gr.Request = None,
            profile: Optional[gr.OAuthProfile] = None,
        ):
            """Load and display result details."""
            username, _ = _get_username(request, profile, session_id)

            if not username or not analysis_id:
                return (
                    gr.Accordion(open=False),
                    "No result selected",
                    gr.Image(visible=False),
                    gr.Dataframe(visible=False),
                    gr.Dataframe(visible=False),
                    gr.Textbox(visible=False),
                )

            try:
                loaded = load_analysis_results(username, analysis_id)

                if loaded is None:
                    return (
                        gr.Accordion(open=False),
                        "Result not found",
                        gr.Image(visible=False),
                        gr.Dataframe(visible=False),
                        gr.Dataframe(visible=False),
                        gr.Textbox(value="Result not found", visible=True),
                    )

                metadata, mask, aeon_df, paladin_df = loaded

                # Format aeon results with human-readable cancer subtype names
                if aeon_df is not None and len(aeon_df) > 0:
                    from mosaic.ui.utils import get_oncotree_code_name

                    aeon_df = aeon_df.reset_index()
                    # Rename index column to "Cancer Subtype" if needed
                    if aeon_df.columns[0] != "Cancer Subtype":
                        aeon_df = aeon_df.rename(
                            columns={aeon_df.columns[0]: "Cancer Subtype"}
                        )
                    # Add human-readable names
                    aeon_df["Cancer Subtype"] = [
                        f"{get_oncotree_code_name(code)} ({code})"
                        for code in aeon_df["Cancer Subtype"]
                    ]
                    # Round confidence scores
                    for col in aeon_df.columns[1:]:
                        aeon_df[col] = pd.to_numeric(
                            aeon_df[col], errors="coerce"
                        ).round(3)

                # Round biomarker probabilities as in the main results table
                # ("Score" in results saved before the column was renamed).
                for col in ("Prob. Present", "Score"):
                    if paladin_df is not None and col in paladin_df.columns:
                        paladin_df[col] = pd.to_numeric(
                            paladin_df[col], errors="coerce"
                        ).round(3)

                # Aeon is skipped when the cancer subtype was provided; its
                # saved table then only repeats the given subtype at 1.0.
                provided = metadata.settings.get("cancer_subtype")
                aeon_ran = provided in (None, "", "Unknown")
                if not aeon_ran:
                    aeon_df = None

                # Format metadata
                settings_md = "### Analysis Settings\n\n"
                for key, value in metadata.settings.items():
                    if key == "paladin_weights":
                        value = PALADIN_WEIGHTS_LABELS.get(value, value)
                    elif isinstance(value, list):
                        value = ", ".join(map(str, value))
                    settings_md += f"- **{key}**: {value}\n"

                # Format cancer subtype with readable name
                subtype_display = metadata.cancer_subtype or "Unknown"
                if subtype_display and subtype_display != "Unknown":
                    from mosaic.ui.utils import get_oncotree_code_name

                    name = get_oncotree_code_name(subtype_display)
                    if name and name != subtype_display:
                        subtype_display = f"{name} ({subtype_display})"

                metadata_text = (
                    f"### {metadata.slide_name}\n\n"
                    f"**Analysis ID:** {metadata.analysis_id}\n\n"
                    f"**Date:** {metadata.timestamp[:19]}\n\n"
                    + (
                        f"**Predicted Subtype:** {subtype_display}\n\n"
                        if aeon_ran
                        else f"**Cancer Subtype:** {subtype_display} "
                        "(provided; Aeon not run)\n\n"
                    )
                    + settings_md
                )

                return (
                    gr.Accordion(open=True),
                    metadata_text,
                    (
                        gr.Image(value=mask, visible=True)
                        if mask
                        else gr.Image(visible=False)
                    ),
                    (
                        gr.Dataframe(value=aeon_df, visible=True)
                        if aeon_df is not None
                        else gr.Dataframe(visible=False)
                    ),
                    (
                        gr.Dataframe(value=paladin_df, visible=True)
                        if paladin_df is not None
                        else gr.Dataframe(visible=False)
                    ),
                    gr.Textbox(visible=False),
                )

            except Exception as e:
                logger.error(f"Failed to load result details {analysis_id}: {e}")
                return (
                    gr.Accordion(open=False),
                    "Error loading result",
                    gr.Image(visible=False),
                    gr.Dataframe(visible=False),
                    gr.Dataframe(visible=False),
                    gr.Textbox(value=f"Error: {str(e)}", visible=True),
                )

        def download_result_zip(
            analysis_id,
            session_id: str = "",
            request: gr.Request = None,
            profile: Optional[gr.OAuthProfile] = None,
        ):
            """Create and download ZIP of result files."""
            username, _ = _get_username(request, profile, session_id)

            if not username or not analysis_id:
                return gr.File(visible=False), gr.Textbox(
                    value="Not logged in or no result selected", visible=True
                )

            try:
                zip_path = create_results_zip(username, analysis_id)

                if zip_path is None:
                    return gr.File(visible=False), gr.Textbox(
                        value="Result not found", visible=True
                    )

                return gr.File(value=str(zip_path), visible=True), gr.Textbox(
                    value="ZIP ready: click the file below to download it",
                    visible=True,
                )

            except Exception as e:
                logger.error(f"Failed to create ZIP for {analysis_id}: {e}")
                return gr.File(visible=False), gr.Textbox(
                    value=f"Error: {str(e)}", visible=True
                )

        def delete_result(
            analysis_id,
            session_id: str = "",
            request: gr.Request = None,
            profile: Optional[gr.OAuthProfile] = None,
        ):
            """Delete an analysis result."""
            if analysis_id == DELETE_CANCELLED:
                return _delete_feedback("Deletion cancelled.")
            username, _ = _get_username(request, profile, session_id)

            if not username or not analysis_id:
                return _delete_feedback("Not logged in or no result selected", ok=False)

            try:
                success = delete_analysis_results(username, analysis_id)

                if success:
                    return _delete_feedback(f"Deleted result {analysis_id}")
                else:
                    return _delete_feedback("Result not found", ok=False)

            except Exception as e:
                logger.error(f"Failed to delete result {analysis_id}: {e}")
                return _delete_feedback(f"Error: {str(e)}", ok=False)

        # Build inputs lists — include session_id_component when provided
        _sid = [session_id_component] if session_id_component is not None else []

        # Wire up events
        refresh_results_btn.click(
            load_results,
            inputs=_sid or None,
            outputs=[results_table, result_action_status, result_download_file],
        )

        view_result_btn.click(
            view_result_details,
            inputs=[selected_analysis_id] + _sid,
            outputs=[
                result_details,
                result_metadata_md,
                result_mask_img,
                result_aeon_df,
                result_paladin_df,
                result_action_status,
            ],
        )

        download_zip_btn.click(
            download_result_zip,
            inputs=[selected_analysis_id] + _sid,
            outputs=[result_download_file, result_action_status],
        )

        delete_result_btn.click(
            delete_result,
            inputs=[selected_analysis_id] + _sid,
            js=_confirm_js("Delete this result? This cannot be undone."),
            outputs=[result_action_status],
        ).then(
            load_results,  # Refresh after delete
            inputs=_sid or None,
            outputs=[results_table, result_action_status, result_download_file],
        )

        def on_result_row_select(evt: gr.SelectData, table_data):
            """Auto-fill analysis ID when a row is clicked."""
            if table_data is not None and len(table_data) > 0:
                row = evt.index[0]
                return str(table_data.iloc[row, 0])  # Analysis ID column
            return ""

        results_table.select(
            on_result_row_select,
            inputs=[results_table],
            outputs=[selected_analysis_id],
        )

    return {
        "results_table": results_table,
        "refresh_btn": refresh_results_btn,
        "load_results": load_results,
        "result_action_status": result_action_status,
        "result_download_file": result_download_file,
    }
