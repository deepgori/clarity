/* Clarity account-brief renderer, shared by the homepage and /crustdata.
   ClarityBrief.render(container, clarityResponse, {label, onCopy}) */
(function () {
    var SOURCE_LABELS = { website: "Website", news: "News", github: "GitHub", jobs: "Job boards", community: "Hacker News", reviews: "Reviews", company_data: "Company data (Crustdata)" };
    var RECORD_RE = /^crustdata:\/\/company\/(.+)$/;

    function el(tag, attrs, children) {
        var n = document.createElement(tag);
        if (attrs) Object.keys(attrs).forEach(function (k) {
            if (k === "text") n.textContent = attrs[k];
            else if (k === "class") n.className = attrs[k];
            else n.setAttribute(k, attrs[k]);
        });
        (children || []).forEach(function (c) {
            if (c === null || c === undefined || c === "") return;
            n.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
        });
        return n;
    }
    function isRecord(u) { return RECORD_RE.test(u || ""); }
    function tag(on) { return on ? el("span", { class: "cdtag", text: "Crustdata" }) : null; }
    function sec(label, sub, body) {
        return el("section", { class: "sec" }, [el("div", { class: "rail" }, [label, sub ? el("small", { text: sub }) : null]), el("div", {}, [body])]);
    }
    function evidenceWord(c) { return c >= 0.75 ? "Strong" : c >= 0.5 ? "Moderate" : "Thin"; }
    function sourceKeys(checked) { return Object.keys(SOURCE_LABELS).filter(function (k) { return k !== "company_data" || k in checked; }); }
    function fromRecord(h) { return /\(Crustdata\)|Crustdata tracks|Crustdata record/.test(h || ""); }

    // --- Brief ---------------------------------------------------------------------
    function render(memoEl, data, opts) {
        opts = opts || {};
        memoEl.textContent = "";
        var intel = data.intelligence, strat = intel.sales_strategy || {};
        var cites = [];
        function fn(url) {
            if (!url || !(/^https?:\/\//i.test(url) || isRecord(url))) return null;
            var i = cites.indexOf(url);
            if (i === -1) { cites.push(url); i = cites.length - 1; }
            return el("sup", { class: "fn" }, [el("a", { href: "#src-" + (i + 1), title: isRecord(url) ? "Crustdata company record" : url, text: String(i + 1) })]);
        }
        var checked = data.sources_checked || {}, ignored = intel.ignored_sources || [];
        var keys = sourceKeys(checked);
        var usable = keys.filter(function (k) { return checked[k] && ignored.indexOf(k) === -1; }).length;
        var facts = el("dl", { class: "facts" });
        [["Industry", intel.industry], ["Stage", intel.stage],
         opts.hideFit ? null : ["Fit", Math.round((strat.relevance_score || 0) * 100) + "% for " + (data.seller_domain || "the seller")],
         ["Evidence", evidenceWord(intel.overall_confidence || 0) + ", " + usable + " of " + keys.length + " sources usable"],
         ["As of", (intel.data_freshness || "").replace(/^Data is current as of /, "")]].forEach(function (f) {
            if (!f) return;
            facts.appendChild(el("dt", { text: f[0] })); facts.appendChild(el("dd", { text: f[1] || "Not found" }));
        });
        memoEl.appendChild(el("div", { class: "memo-top" }, [
            el("div", { class: "kicker", text: "Account brief · " + intel.domain + (opts.label ? " · " + opts.label : "") }),
            el("h2", { text: intel.company_name }), el("p", { class: "what", text: intel.what_they_do }), facts
        ]));

        if (strat.recommended_angle) {
            var plan = el("dl", { class: "facts" });
            [["Why", strat.relevance_reasoning], ["Timing", strat.timing_assessment], ["Buyer", strat.decision_maker_profile],
             ["Avoid", (strat.avoid_topics || []).join("; ")]].forEach(function (f) {
                if (!f[1]) return;
                plan.appendChild(el("dt", { text: f[0] })); plan.appendChild(el("dd", { text: f[1] }));
            });
            memoEl.appendChild(sec("The angle", "How to pitch " + (data.seller_domain || "the seller") + " here.",
                el("div", {}, [el("p", { class: "bottom-line", text: strat.recommended_angle }), plan])));
        }

        var signals = intel.signals || [];
        if (signals.length) {
            var ol = el("ul", { class: "moves" });
            signals.forEach(function (s) {
                var cd = isRecord(s.source_url);
                ol.appendChild(el("li", { class: cd ? "cd" : "" }, [el("div", {}, [s.signal, fn(s.source_url), tag(cd)]), el("div", { class: "why", text: s.implication })]));
            });
            memoEl.appendChild(sec("What's moving", "Recent changes, and what they mean for the pitch.", ol));
        }

        var cons = intel.contradictions || [];
        var body;
        if (cons.length) {
            body = el("ul", { class: "contra" });
            cons.forEach(function (c) {
                var cd = isRecord(c.source_a) || isRecord(c.source_b);
                body.appendChild(el("li", { class: cd ? "cd" : "" }, [
                    el("div", { class: "claim" }, [el("q", { text: c.claim_a }), fn(c.source_a)]),
                    el("div", { class: "vs", text: "But" }),
                    el("div", { class: "claim" }, [c.claim_b, fn(c.source_b), tag(cd)]),
                    el("div", { class: "impl", text: c.sales_implication })
                ]));
            });
        } else {
            body = el("p", { class: "none", text: "None survived the checks. Clarity reports a contradiction only when evidence points the other way." });
        }
        memoEl.appendChild(sec("Where the story doesn't hold", "Their claims against independent sources.", body));

        var hiring = intel.hiring_signals || [];
        if (hiring.length) {
            var hl = el("ul", { class: "hiring" });
            hiring.forEach(function (h) { hl.appendChild(el("li", { class: fromRecord(h) ? "cd" : "" }, [h, tag(fromRecord(h))])); });
            memoEl.appendChild(sec("Hiring", "Lines marked Crustdata are written by code.", hl));
        }

        if (data.suggested_email) {
            memoEl.appendChild(sec("First email", "Written from the brief above, for " + (data.seller_domain || "the seller") + ".",
                el("div", { class: "letter" }, [el("div", { class: "note", text: data.suggested_email })])));
        }

        var srcList = el("ol");
        cites.forEach(function (u, i) {
            var rec = u.match(RECORD_RE);
            if (rec) {
                srcList.appendChild(el("li", { id: "src-" + (i + 1) }, [el("a", { href: "https://crustdata.com", target: "_blank", rel: "noopener", text: "Crustdata company record" }), " for " + rec[1] + " (headcount, funding rounds, tracked roles)"]));
                return;
            }
            var shown = u.replace(/^https?:\/\/(www\.)?/, "");
            if (shown.length > 72) shown = shown.slice(0, 70) + "…";
            srcList.appendChild(el("li", { id: "src-" + (i + 1) }, [el("a", { href: u, target: "_blank", rel: "noopener nofollow", text: shown })]));
        });
        var cov = el("div", { class: "coverage" }, ["Checked: "]);
        keys.forEach(function (k) {
            var ok = checked[k], off = ok && ignored.indexOf(k) !== -1;
            cov.appendChild(el("span", { class: off ? "off" : ok ? "ok" : "no", text: SOURCE_LABELS[k] + (off ? " (not this company's live board)" : "") }));
        });
        memoEl.appendChild(el("section", { class: "sec sources" }, [el("div", { class: "rail", text: "Sources" }), el("div", {}, [cites.length ? srcList : null, cov])]));
        memoEl.style.display = "block";
    }

    window.ClarityBrief = { render: render, el: el, isRecord: isRecord, tag: tag, fromRecord: fromRecord, sec: sec };
})();
