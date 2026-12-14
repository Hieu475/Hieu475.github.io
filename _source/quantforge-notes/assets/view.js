// Theme switch, wide / narrow layout, post filtering and copy buttons. The pages work without it.
(function () {
    const root = document.documentElement;
    const vi = root.lang === "vi";

    function load(key) {
        try {
            return localStorage.getItem(key);
        } catch (e) {
            return null;
        }
    }

    function save(key, value) {
        try {
            localStorage.setItem(key, value);
        } catch (e) {
            // storage blocked: the choice lasts for this page only
        }
    }

    const theme = document.querySelector(".themesw");
    if (theme) {
        theme.addEventListener("click", function () {
            const system = window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
            const next = (root.dataset.theme || system) === "dark" ? "light" : "dark";
            root.dataset.theme = next;
            save("qf-theme", next);
            document.dispatchEvent(new Event("themechange"));
        });
    }

    // wide ("ngang") / narrow ("dọc") layout of a post, remembered per browser
    if (document.querySelector("main > article.post > details.toc")) {
        let wide = load("qf-view") !== "narrow";
        const button = document.createElement("button");
        button.type = "button";
        button.className = "pill viewsw";
        const apply = function () {
            root.classList.toggle("wide", wide);
            button.textContent = wide ? (vi ? "Xem dọc" : "Narrow view") : (vi ? "Xem ngang" : "Wide view");
        };
        button.addEventListener("click", function () {
            wide = !wide;
            save("qf-view", wide ? "wide" : "narrow");
            apply();
        });
        document.querySelector("header.top nav").appendChild(button);
        apply();
    }

    // filter the post list by text and tag
    const query = document.getElementById("q");
    if (query) {
        const cards = document.querySelectorAll(".list .card");
        const chips = document.querySelectorAll(".chips .tag");
        let tag = new URLSearchParams(location.search).get("tag") || "";
        const filter = function () {
            const words = query.value.toLowerCase().split(/\s+/).filter(Boolean);
            let shown = 0;
            cards.forEach(function (card) {
                const tagged = !tag || card.dataset.tags.split(" ").includes(tag);
                const found = words.every(function (w) {
                    return card.dataset.search.includes(w);
                });
                card.hidden = !(tagged && found);
                if (!card.hidden) {
                    shown += 1;
                }
            });
            chips.forEach(function (chip) {
                chip.classList.toggle("on", chip.dataset.tag === tag);
            });
            document.querySelector(".list .none").hidden = shown > 0;
        };
        query.addEventListener("input", filter);
        chips.forEach(function (chip) {
            chip.addEventListener("click", function () {
                tag = chip.dataset.tag;
                history.replaceState(null, "", tag ? "?tag=" + tag : location.pathname);
                filter();
            });
        });
        document.addEventListener("keydown", function (event) {
            if (event.key === "/" && document.activeElement !== query) {
                event.preventDefault();
                query.focus();
            }
        });
        filter();
    }

    function copyOn(button, text) {
        button.addEventListener("click", function () {
            const label = button.textContent;
            navigator.clipboard.writeText(text()).then(function () {
                button.textContent = "✓";
                setTimeout(function () {
                    button.textContent = label;
                }, 1200);
            });
        });
    }

    const link = document.querySelector(".copylink");
    if (link) {
        copyOn(link, function () {
            return location.href;
        });
    }
    document.querySelectorAll("pre").forEach(function (pre) {
        const code = pre.querySelector("code");
        if (!code) {
            return;
        }
        const button = document.createElement("button");
        button.type = "button";
        button.className = "pill copycode";
        button.textContent = "Copy";
        copyOn(button, function () {
            return code.textContent;
        });
        pre.appendChild(button);
    });

    const diagrams = document.querySelectorAll("pre.mermaid");
    if (diagrams.length) {
        const sources = Array.from(diagrams, function (el) {
            return el.textContent;
        });
        const media = window.matchMedia("(prefers-color-scheme: dark)");
        const draw = function () {
            const dark = (root.dataset.theme || (media.matches ? "dark" : "light")) === "dark";
            diagrams.forEach(function (el, i) {
                el.removeAttribute("data-processed");
                el.textContent = sources[i];
            });
            window.mermaid.initialize({ startOnLoad: false, theme: dark ? "dark" : "neutral" });
            window.mermaid.run({ nodes: diagrams });
        };
        const script = document.createElement("script");
        script.src = "https://cdn.jsdelivr.net/npm/mermaid@11.4.1/dist/mermaid.min.js";
        script.addEventListener("load", function () {
            draw();
            document.addEventListener("themechange", draw);
            media.addEventListener("change", draw);
        });
        document.head.appendChild(script);
    }
})();
