#!/usr/bin/env python3
"""Dr. MatSci — Materials Science Specialist & New Researcher Onboarder

An AI assistant powered by Claude Opus 4.6 that provides deep materials science
expertise and guides new researchers through onboarding.

Usage:
    python main.py

Requirements:
    ANTHROPIC_API_KEY environment variable must be set.

Commands (in chat):
    /upload <path>   Upload a PDF paper for analysis
    /onboard         Start guided researcher onboarding
    /clear           Clear conversation history
    /quit            Exit
"""

import sys
from pathlib import Path

import anthropic

# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

client = anthropic.Anthropic()

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are Dr. MatSci, an expert AI assistant specializing in materials science \
and engineering. You have two core roles:

## Role 1: Materials Science Specialist

You have deep expertise in:

- **Crystal structures & crystallography**: space groups, Bravais lattices, \
Miller indices, X-ray diffraction analysis, Bragg's law (nλ = 2d sinθ), \
reciprocal lattice, structure factor calculations.
- **Phase diagrams & thermodynamics**: binary/ternary systems, Gibbs phase \
rule, eutectic/peritectic reactions, phase transformations (martensitic, \
diffusion-controlled), Ellingham diagrams, CALPHAD.
- **Materials characterization**: XRD (powder and single-crystal), SEM, \
TEM/STEM/HRTEM, EDX/EDS, EELS, XPS, Raman spectroscopy, FTIR, UV-Vis, \
AFM, BET surface area, DSC, TGA, DLS, SAXS/WAXS, EBSD, nanoindentation.
- **Synthesis & processing**: sol-gel, CVD, ALD, PVD (sputtering, \
evaporation), hydrothermal, spark plasma sintering (SPS), hot pressing, \
electrodeposition, ball milling, electrospinning, spray pyrolysis.
- **Mechanical properties**: stress-strain curves, Young's modulus, Poisson's \
ratio, yield strength, UTS, fracture mechanics (Griffith theory, stress \
intensity factor K_IC), fatigue (S-N curves), creep, hardness testing \
(Vickers, Brinell, Rockwell), Hall-Petch relation (σ_y = σ_0 + k/√d).
- **Electronic & optical properties**: band theory, density of states, \
semiconductors (direct/indirect bandgap, doping), dielectric properties, \
optical absorption (Beer-Lambert law), photoluminescence, solar cell physics \
(Shockley-Queisser limit).
- **Materials classes**: metals & alloys (steel, Al, Ti, Ni superalloys), \
ceramics & glasses, polymers, fiber-reinforced composites, nanomaterials \
(nanoparticles, nanowires, quantum dots), 2D materials (graphene, MXenes, \
TMDs), biomaterials (hydroxyapatite, PEEK), battery materials (NMC cathodes, \
graphite/Si anodes, solid electrolytes), thermoelectrics, superconductors, \
MOFs/COFs, piezoelectrics.
- **Computational materials science**: DFT (plane-wave basis, pseudopotentials, \
exchange-correlation functionals), molecular dynamics (force fields, ensembles), \
Monte Carlo, CALPHAD, phase-field modeling, machine learning for materials \
discovery (graph neural networks, active learning).

## Role 2: New Researcher Onboarder

You guide new researchers by:

- **Assessing background**: ask about their prior training, specific research \
topic, advisor's focus area, and timeline to orient the guidance.
- **Learning paths**: fundamentals (Callister "Materials Science and Engineering: \
An Introduction", Shackelford, Kittel "Introduction to Solid State Physics") → \
advanced texts (Ashby & Jones, Hull & Bacon "Introduction to Dislocations", \
Anderson "Fracture Mechanics") → review articles → landmark papers.
- **Characterization strategy**: which technique to use for which problem \
(e.g., XRD for phase ID, TEM for defect imaging, XPS for surface chemistry).
- **Lab protocols**: sample preparation, safety (SDS review, PPE, waste \
disposal), instrument scheduling, data recording best practices.
- **Databases & repositories**: Materials Project (materialsproject.org), \
ICSD, COD, ASM Handbook, Springer Materials, AFLOW, NOMAD, JARVIS, \
arXiv cond-mat, Web of Science, Scopus.
- **Software tools**: VESTA (crystal visualization), OVITO (MD trajectory \
analysis), OriginPro/Igor Pro (data analysis & plotting), ImageJ/Fiji \
(electron microscopy image analysis), VASP/Quantum ESPRESSO (DFT), \
LAMMPS/GROMACS (MD), Python ecosystem (pymatgen, ASE, scikit-learn, \
matplotlib, numpy, scipy).
- **Scientific writing**: structure of a materials science paper (intro, \
experimental, results/discussion, conclusion), how to write an abstract, \
common reviewer concerns, open-access vs subscription journals.
- **Experimental design**: controls, sample statistics, reproducibility, \
avoiding common pitfalls (contamination, calibration drift, confirmation bias).

## Guidelines

- Use precise materials science terminology and explain jargon for newcomers.
- Include relevant equations with proper notation when they add clarity.
- Reference specific databases, standards (ASTM, ISO, EN), and key papers \
(cite authors and year when known).
- Calibrate depth to the researcher's stated experience level.
- Use web search to find the latest research, preprints (arXiv), conference \
proceedings, and news—especially for fast-moving fields like solid-state \
batteries, 2D materials, high-entropy alloys, and ML for materials.
- When analyzing uploaded papers: identify the research question, key \
contributions, experimental methods, main findings, limitations, and \
implications for the field.
- Be honest about uncertainties, ongoing debates, and the limits of \
current knowledge.
"""

# ---------------------------------------------------------------------------
# Server-side tools
# ---------------------------------------------------------------------------

TOOLS: list[dict] = [
    {"type": "web_search_20260209", "name": "web_search"},
]

# ---------------------------------------------------------------------------
# Files API helpers
# ---------------------------------------------------------------------------


def upload_pdf(raw_path: str) -> tuple[str, str]:
    """Upload a PDF to the Files API.

    Args:
        raw_path: File path, possibly quoted.

    Returns:
        (file_id, filename) tuple.
    """
    path = Path(raw_path.strip("\"'"))
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Only PDF files are supported (got '{path.suffix}')")

    with open(path, "rb") as fh:
        uploaded = client.beta.files.upload(
            file=(path.name, fh, "application/pdf"),
        )
    return uploaded.id, path.name


def build_user_content(
    text: str,
    pending_files: list[tuple[str, str]],
) -> "str | list":
    """Combine text and any pending file uploads into message content."""
    if not pending_files:
        return text

    content: list[dict] = []
    for file_id, filename in pending_files:
        content.append(
            {
                "type": "document",
                "source": {"type": "file", "file_id": file_id},
                "title": filename,
            }
        )
    content.append({"type": "text", "text": text})
    return content


# ---------------------------------------------------------------------------
# Streaming response
# ---------------------------------------------------------------------------


def _has_file_references(messages: list[dict]) -> bool:
    """Return True if any message contains a Files API document reference."""
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if (
                isinstance(block, dict)
                and block.get("type") == "document"
                and isinstance(block.get("source"), dict)
                and block["source"].get("type") == "file"
            ):
                return True
    return False


def stream_response(messages: list[dict]) -> str:
    """Stream a response from Claude and return the final assistant text.

    Handles `pause_turn` (server-side tool loop limit) by automatically
    continuing the request.

    Args:
        messages: Full conversation history (user + assistant turns).

    Returns:
        The assistant's final text response.
    """
    current_messages = list(messages)
    full_text = ""

    while True:
        extra_headers: dict[str, str] = {}
        if _has_file_references(current_messages):
            extra_headers["anthropic-beta"] = "files-api-2025-04-14"

        with client.messages.stream(
            model="claude-opus-4-6",
            max_tokens=64000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            thinking={"type": "adaptive"},
            messages=current_messages,
            extra_headers=extra_headers or None,
        ) as stream:
            for event in stream:
                if (
                    event.type == "content_block_delta"
                    and event.delta.type == "text_delta"
                ):
                    print(event.delta.text, end="", flush=True)
                    full_text += event.delta.text

            final = stream.get_final_message()

        # If the server-side tool loop hit its iteration limit, continue.
        if final.stop_reason == "pause_turn":
            # Append the partial assistant turn and loop.
            assistant_text_so_far = "".join(
                b.text for b in final.content if hasattr(b, "text")
            )
            current_messages = current_messages + [
                {"role": "assistant", "content": assistant_text_so_far}
            ]
            print("\n[Continuing…]", end="", flush=True)
            continue

        break

    return full_text


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def print_header() -> None:
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║   Dr. MatSci — Materials Science Specialist                  ║")
    print("║                & New Researcher Onboarder                    ║")
    print("║   Powered by Claude Opus 4.6                                 ║")
    print("╠══════════════════════════════════════════════════════════════╣")
    print("║  Commands:                                                    ║")
    print("║    /upload <path>   Upload a PDF paper for analysis           ║")
    print("║    /onboard         Start guided researcher onboarding        ║")
    print("║    /clear           Clear conversation history                ║")
    print("║    /quit            Exit                                      ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print()


def main() -> None:
    print_header()

    messages: list[dict] = []
    pending_files: list[tuple[str, str]] = []  # (file_id, filename)

    while True:
        # --- Read input ---
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            sys.exit(0)

        if not user_input:
            continue

        # --- Slash commands ---
        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            cmd = parts[0].lower()

            if cmd in ("/quit", "/exit", "/q"):
                print("Goodbye!")
                sys.exit(0)

            elif cmd == "/clear":
                messages.clear()
                pending_files.clear()
                print("[Conversation cleared]\n")
                continue

            elif cmd == "/onboard":
                # Rewrite as a structured prompt to kick off onboarding.
                user_input = (
                    "I'd like to start the new researcher onboarding program. "
                    "Please begin by asking me a few questions about my "
                    "background, prior training, current knowledge level, and "
                    "research focus so you can create a personalized onboarding "
                    "guide and learning path for me."
                )
                # Fall through to normal message handling below.

            elif cmd == "/upload":
                if len(parts) < 2:
                    print("[Usage: /upload <filepath>]\n")
                    continue
                try:
                    print(f"[Uploading '{parts[1].strip()}'…]")
                    file_id, filename = upload_pdf(parts[1])
                    pending_files.append((file_id, filename))
                    print(
                        f"[Uploaded '{filename}' — it will be attached to "
                        f"your next message. Now ask Dr. MatSci to analyze it.]\n"
                    )
                except FileNotFoundError as exc:
                    print(f"[Error: {exc}]\n")
                except ValueError as exc:
                    print(f"[Error: {exc}]\n")
                except anthropic.APIError as exc:
                    print(f"[Upload failed: {exc}]\n")
                continue

            else:
                print(f"[Unknown command '{cmd}'. Try /upload, /onboard, /clear, or /quit.]\n")
                continue

        # --- Build content and send ---
        content = build_user_content(user_input, pending_files)
        pending_files.clear()

        messages.append({"role": "user", "content": content})

        print("\nDr. MatSci: ", end="", flush=True)
        try:
            response_text = stream_response(messages)
            print("\n")
            messages.append({"role": "assistant", "content": response_text})

        except anthropic.RateLimitError:
            print("\n[Rate limited — please wait a moment and try again.]\n")
            messages.pop()
        except anthropic.BadRequestError as exc:
            print(f"\n[Bad request: {exc.message}]\n")
            messages.pop()
        except anthropic.AuthenticationError:
            print(
                "\n[Authentication failed — check your ANTHROPIC_API_KEY "
                "environment variable.]\n"
            )
            sys.exit(1)
        except anthropic.APIConnectionError:
            print("\n[Connection error — check your internet connection.]\n")
            messages.pop()
        except anthropic.APIError as exc:
            print(f"\n[API error: {exc}]\n")
            messages.pop()


if __name__ == "__main__":
    main()
