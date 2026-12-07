// Wide ("ngang") / narrow ("dọc") layout switch, remembered per browser. Wide is the default on large screens.
(function () {
    var root = document.documentElement, vi = root.lang === "vi";
    var saved = null;
    try { saved = localStorage.getItem("qf-view"); } catch (e) { /* storage blocked */ }
    var wide = saved ? saved === "wide" : window.innerWidth >= 1100;
    var button = document.createElement("button");
    button.type = "button";
    button.className = "viewsw";
    function apply() {
        root.classList.toggle("wide", wide);
        button.textContent = wide ? (vi ? "Xem dọc" : "Narrow view") : (vi ? "Xem ngang" : "Wide view");
        var toc = document.querySelector("article.post > details.toc");
        if (toc) toc.open = wide && window.innerWidth >= 1100;
    }
    button.addEventListener("click", function () {
        wide = !wide;
        try { localStorage.setItem("qf-view", wide ? "wide" : "narrow"); } catch (e) { /* storage blocked */ }
        apply();
    });
    var nav = document.querySelector("header.top nav");
    if (nav) nav.appendChild(button);
    apply();
})();
