(() => {
  "use strict";
  const data = window.EMBER_DATA;
  const viewNames = {
    overview: ["总览", ""],
    experiments: ["实验记录", "每个结果都附上来源和验证边界。"],
    questions: ["研究问题", "把假设、已有证据与尚待验证的部分放在一起。"],
    mechanisms: ["Co-design", "从资源生命周期出发，按实际问题决定机制边界。"],
    decisions: ["决策日志", "记录技术选择，以及选择时已有的证据。"]
  };
  const collections = {
    experiments: data.experiments,
    questions: data.questions,
    mechanisms: data.mechanisms,
    decisions: data.decisions
  };
  const $ = id => document.getElementById(id);
  let currentView = "overview";

  const sourceUrl = path => data.sourceOverrides[path] ||
    data.sourceRoot + path.split("/").map(encodeURIComponent).join("/");
  const addText = (parent, tag, value, className) => {
    const element = document.createElement(tag);
    element.textContent = value;
    if (className) element.className = className;
    parent.append(element);
    return element;
  };

  function createCard(item, collection) {
    const card = document.createElement("article");
    card.className = "record-card";
    const meta = addText(card, "div", "", "record-meta");
    addText(meta, "span", item.status || item.stage || item.date, "badge");
    addText(meta, "span", item.date || item.type || item.stage || "", "meta-note");
    addText(card, "h3", item.title);
    addText(card, "p", item.summary);
    const actions = addText(card, "div", "", "record-actions");
    const detail = addText(actions, "button", "查看详情", "record-detail");
    detail.addEventListener("click", () => openDetail(item, collection));
    const link = addText(actions, "a", "来源文档 ↗", "record-source");
    link.href = sourceUrl(item.source);
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    return card;
  }

  function openDetail(item, collection) {
    $("detail-kicker").textContent = [viewNames[collection][0], item.date || item.stage || item.status].filter(Boolean).join(" · ");
    $("detail-title").textContent = item.title;
    $("detail-summary").textContent = item.summary;
    $("detail-boundary").textContent = item.boundary || (collection === "decisions" ? "这是设计决策，不代表全部候选方案都已实现。" : "这是规划机制，实际实现以仓库实验为准。");
    $("detail-source").href = sourceUrl(item.source);
    $("detail").showModal();
  }

  function renderCollection() {
    const items = collections[currentView];
    const query = $("search").value.trim().toLocaleLowerCase();
    const status = $("status-filter").value;
    const selected = items.filter(item => {
      const matchesStatus = status === "all" || (item.status || item.stage) === status;
      const text = [item.title, item.summary, item.boundary, item.source].join(" ").toLocaleLowerCase();
      return matchesStatus && text.includes(query);
    });
    $("record-list").replaceChildren(...selected.map(item => createCard(item, currentView)));
    $("list-summary").textContent = `${selected.length} / ${items.length} 条记录`;
    $("empty").hidden = selected.length !== 0;
  }

  function showView(view, updateHash = true) {
    currentView = Object.hasOwn(collections, view) ? view : "overview";
    $("overview").hidden = currentView !== "overview";
    $("collection").hidden = currentView === "overview";
    $("breadcrumb").textContent = viewNames[currentView][0];
    document.title = `${viewNames[currentView][0]} · Ember Research Lab`;
    for (const button of document.querySelectorAll("[data-view]")) {
      if (button.dataset.view === currentView) button.setAttribute("aria-current", "page");
      else button.removeAttribute("aria-current");
    }
    if (currentView !== "overview") {
      $("collection-kicker").textContent = `EMBER / ${currentView.toUpperCase()}`;
      $("collection-title").textContent = viewNames[currentView][0];
      $("collection-description").textContent = viewNames[currentView][1];
      $("search").value = "";
      const statuses = [...new Set(collections[currentView].map(item => item.status || item.stage).filter(Boolean))];
      $("status-filter").replaceChildren(new Option("全部状态", "all"), ...statuses.map(value => new Option(value, value)));
      renderCollection();
    }
    if (updateHash) history.replaceState(null, "", `#${currentView}`);
    window.scrollTo({ top: 0, behavior: "instant" });
    $("main").focus({ preventScroll: true });
  }

  $("updated").textContent = `更新于 ${data.updated}`;
  $("overview-date").textContent = data.updated;
  for (const id of ["repo-link", "top-repo", "footer-repo"]) $(id).href = data.repository;
  for (const key of Object.keys(collections)) $("count-" + key).textContent = String(collections[key].length).padStart(2, "0");
  $("recent-list").replaceChildren(...data.experiments.slice(-3).reverse().map(item => createCard(item, "experiments")));
  document.querySelectorAll("[data-view]").forEach(button => button.addEventListener("click", () => showView(button.dataset.view)));
  document.querySelectorAll("[data-go]").forEach(button => button.addEventListener("click", () => showView(button.dataset.go)));
  $("search").addEventListener("input", renderCollection);
  $("status-filter").addEventListener("change", renderCollection);
  $("detail-close").addEventListener("click", () => $("detail").close());
  $("detail").addEventListener("click", event => { if (event.target === $("detail")) $("detail").close(); });
  window.addEventListener("hashchange", () => showView(location.hash.slice(1), false));
  showView(location.hash.slice(1), false);
})();
