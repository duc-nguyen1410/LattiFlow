// The home page: the window whose script changes step by step, and the two clips with a slider.
// Without this file the first step, all texts and the charts are there, and nothing moves.
(() => {
    "use strict";
    const all = (selector, root = document) => [...root.querySelectorAll(selector)];
    const still = matchMedia("(prefers-reduced-motion: reduce)").matches;   // then no clip starts by itself

    // A still picture and a clip are loaded only when they are needed.
    const showPicture = clip => {
        if (clip.dataset.poster) clip.poster = clip.dataset.poster;
        delete clip.dataset.poster;
    };
    // Some phones let a clip start only after a touch: then refused() is called.
    const play = (clip, refused) => clip.play().catch(error => {
        if (error.name === "NotAllowedError") refused();
    });

    // ---- the window ----
    const win = document.querySelector(".lf-win");
    if (win) {
        const steps = all(".lf-step", win), clips = steps.map(step => step.querySelector("video"));
        const buttons = all(".lf-chips button", win), rows = all(".lf-chips", win), tabs = all(".lf-tabs button", win);
        const playButton = win.querySelector("[data-do=play]");
        let now = 0, playing = !still, visible = false;
        let tour = !still;                      // at the end of a clip the next step follows
        win.classList.add("lf-live");

        const label = () => { playButton.textContent = playing ? "Pause" : "Play"; };
        const inWindow = n => (n + steps.length) % steps.length;
        const start = clip => {
            showPicture(clip);
            if (!clip.src) clip.src = clip.dataset.src;
            play(clip, () => {
                playing = false;
                label();
            });
        };

        // Rows of buttons that are too long scroll sideways; the steps fade out where their row goes on.
        const fade = () => rows.forEach(row => {
            row.classList.toggle("lf-left", row.scrollLeft > 1);
            row.classList.toggle("lf-right", row.scrollWidth - row.clientWidth - row.scrollLeft > 1);
        });
        const center = () => {                  // the chosen buttons into the middle of their rows
            for (const b of [tabs[steps[now].dataset.tab], buttons[now]]) {
                const row = b.parentNode, place = b.getBoundingClientRect(), frame = row.getBoundingClientRect();
                row.scrollLeft += place.left - frame.left - (frame.width - place.width) / 2;
            }
            fade();
        };

        const go = n => {
            clips[now].pause();
            now = inWindow(n);
            const tab = steps[now].dataset.tab;
            steps.forEach((step, i) => step.classList.toggle("lf-on", i === now));
            rows.forEach(row => row.classList.toggle("lf-on", row.dataset.tab === tab));
            tabs.forEach(b => b.toggleAttribute("aria-current", b.dataset.tab === tab));
            buttons.forEach((b, i) => {
                b.toggleAttribute("aria-current", i === now);
                b.firstChild.style.width = 0;
            });
            center();
            showPicture(clips[now]);
            clips[now].currentTime = 0;
            if (playing && visible) start(clips[now]);
        };
        const choose = n => {                   // by hand: the walk stops, the clip of this step repeats
            tour = false;
            go(n);
        };

        all("[data-go]", win).forEach(b => {
            b.onclick = () => choose(+b.dataset.go);
            b.onpointerenter = b.onfocus = () => showPicture(clips[+b.dataset.go]);
        });
        win.querySelector("[data-do=back]").onclick = () => choose(now - 1);
        win.querySelector("[data-do=next]").onclick = () => choose(now + 1);
        playButton.onclick = () => {
            playing = !playing;
            if (playing) {
                tour = true;
                start(clips[now]);
            } else clips[now].pause();
            label();
        };

        clips.forEach((clip, i) => {
            clip.onended = () => {
                if (tour) go(i + 1);
                else start(clip);
            };
            clip.ontimeupdate = () => {
                buttons[i].firstChild.style.width = 100 * clip.currentTime / clip.duration + "%";
                const next = clips[inWindow(i + 1)];
                if (tour && !next.src && clip.duration - clip.currentTime < 2) {       // the next step is near
                    showPicture(next);
                    next.preload = "auto";
                    next.src = next.dataset.src;
                }
            };
        });

        new IntersectionObserver(entries => {
            visible = entries[0].isIntersecting;
            if (!visible) clips[now].pause();
            else if (playing) start(clips[now]);
        }, { threshold: 0.15 }).observe(win);

        // index.html#body_porous opens that step
        const fromAddress = () => {
            const n = steps.findIndex(step => "#" + step.id === location.hash);
            if (n >= 0) choose(n);
        };
        addEventListener("hashchange", fromAddress);
        rows.forEach(row => { row.onscroll = fade; });
        addEventListener("resize", fade);
        go(0);
        fromAddress();
        label();
        document.fonts.ready.then(center);      // the letters of the page are wider than those before them
    }

    // ---- a clip with a chart and a slider ----
    for (const box of all(".lf-ask")) {
        const clip = box.querySelector("video"), chart = box.querySelector(".lf-chart"), slider = box.querySelector("input");
        const dot = box.querySelector(".lf-dot"), text = box.querySelector(".lf-now");
        const states = JSON.parse(chart.dataset.states);   // start and end in the clip (s), value, x, y, text
        let shown = -1, held = -1;                          // held: the state that the reader has chosen
        let playing = !still, visible = false, loading;

        const button = document.createElement("button");
        button.type = "button";
        button.className = "lf-play";
        clip.after(button);
        const label = () => { button.textContent = playing ? "Pause" : "Play"; };

        const show = i => {
            if (i === shown) return;
            shown = i;
            const [, , value, x, y, words] = states[i];
            dot.setAttribute("cx", x);
            dot.setAttribute("cy", y);
            text.textContent = words;
            slider.value = value;
            slider.setAttribute("aria-valuetext", words);
        };

        // The whole clip is read first: then the slider can jump to any time on any server.
        const load = () => loading ||= fetch(clip.dataset.src).then(answer => answer.blob()).then(URL.createObjectURL)
            .catch(() => clip.dataset.src).then(source => new Promise(done => {
                showPicture(clip);
                clip.onloadeddata = done;
                clip.src = source;
            }));

        const follow = () => {                  // while the clip runs: the marker follows it, a held state repeats
            if (clip.paused) return;
            const t = clip.currentTime;
            if (held < 0) show(Math.max(0, states.findLastIndex(state => t >= state[0] - 0.17)));
            else if (t < states[held][0] - 0.02 || t >= states[held][1] - 0.03) clip.currentTime = states[held][0] + 0.005;
            requestAnimationFrame(follow);
        };
        const run = () => load().then(() => {
            if (playing && visible) play(clip, () => {
                playing = false;
                label();
            }).then(follow);
        });

        let dragged = false;
        slider.onpointerdown = () => { dragged = true; };
        slider.onpointerup = slider.onpointercancel = () => { dragged = false; };
        slider.oninput = () => {
            const distance = states.map(state => Math.abs(state[2] - slider.value));
            held = distance.indexOf(Math.min(...distance));
            if (held === shown && !dragged) held += Math.sign(slider.value - states[shown][2]);     // an arrow key: the next state
            show(held);
            slider.value = states[held][2];
            load().then(() => {
                clip.currentTime = states[held][0] + 0.005;
                if (clip.paused) run();
            });
        };
        clip.onclick = button.onclick = () => {
            if (playing && held < 0) {
                playing = false;
                clip.pause();
            } else {                            // go on through all states
                playing = true;
                held = -1;
                run();
            }
            label();
        };
        clip.onended = () => {
            clip.currentTime = 0;
            run();
        };

        new IntersectionObserver((entries, observer) => {
            if (!entries[0].isIntersecting) return;
            showPicture(clip);
            observer.disconnect();
        }, { rootMargin: "300px" }).observe(clip);
        new IntersectionObserver(entries => {
            visible = entries[0].isIntersecting;
            if (!visible) clip.pause();
            else if (playing) run();
        }, { threshold: 0.35 }).observe(clip);
        show(states.length - 1);
        label();
    }
})();
