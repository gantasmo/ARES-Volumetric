# Documentation deliverables

- When creating or substantially updating a document the user intends to show, share, or present, generate an up-to-date companion PDF alongside its Markdown source. The user explicitly prefers this as the normal workflow; do not ask again each time.
- Keep Markdown as the editable source. Regenerate the PDF after the final document changes and provide links to the shareable PDF.
- Use the repository's reusable exporter at `tools/pdf/export.py`; setup and usage are in `tools/pdf/README.md`. Example: `npm run docs:pdf -- docs/reconstruction-to-ares.md`.
- Verify exports for successful generation and readable content. The text exporter does not render embedded images or Mermaid diagrams; use an appropriate renderer for illustrated documents rather than silently omitting figures.
- Routine internal notes do not all need PDFs unless the user asks or they are intended as shareable deliverables.

## Scientific writing

Public research documents use an impersonal scientific register with complete sentences. The user requires removal of rhetorical parallelism and tricolons. Prose must also avoid second-person address, rhetorical questions, dramatic framing, repeated caveats, and definitions based on what something is not. Technical concepts must be explained for an independent reader. License information belongs in the repository's licensing material unless it is directly relevant to the document. Describe implemented methods and proposed work in their respective sections, preserving measured results and stating experimental conditions directly. Companion PDFs must reflect the final edited text.
