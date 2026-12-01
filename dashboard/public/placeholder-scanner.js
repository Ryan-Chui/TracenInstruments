// PLACEHOLDER scanner picker. Until the scanner code is in, the backend returns
// synthetic scans; this picks whose (a live person or a printed photo of them).
// It stays hidden when /api/scanner reports a real scanner. Remove this file,
// its <script> tags, and the #placeholderScanner divs once the scanner is wired up.
(() => {
    "use strict";

    const box = document.getElementById("placeholderScanner");
    if (!box) return;

    async function scannerRequest(options) {
        const response = await fetch("/api/scanner", {
            cache: "no-store",
            headers: { "Content-Type": "application/json" },
            ...options
        });
        const result = await response.json().catch(() => ({}));
        if (!response.ok || !result.ok) {
            throw new Error(result.error || "Scanner request failed.");
        }
        return result;
    }

    async function showPicker() {
        let info;
        try {
            info = await scannerRequest();
        } catch (error) {
            console.error("Placeholder scanner:", error);
            return;
        }
        if (!info.placeholder) return;

        const label = document.createElement("label");
        label.htmlFor = "placeholderSubject";
        label.textContent = "Placeholder scanner sees:";

        const select = document.createElement("select");
        select.id = "placeholderSubject";
        select.className = "form-control form-control-sm";
        info.subjects.forEach((subject) => {
            select.add(new Option(subject.label, subject.id));
        });
        select.value = info.subject;

        select.addEventListener("change", async () => {
            try {
                const result = await scannerRequest({
                    method: "POST",
                    body: JSON.stringify({ subject: select.value })
                });
                select.value = result.subject;
            } catch (error) {
                console.error("Placeholder scanner:", error);
                select.value = info.subject;
            }
            info.subject = select.value;
        });

        box.append(label, select);
        box.hidden = false;
    }

    showPicker();
})();
