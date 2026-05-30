const fileInput = document.querySelector("#dataset");
const fileName = document.querySelector("#file-name");

if (fileInput && fileName) {
  fileInput.addEventListener("change", () => {
    fileName.textContent = fileInput.files.length ? fileInput.files[0].name : "No file selected";
  });
}

document.querySelectorAll("form").forEach((form) => {
  form.addEventListener("submit", () => {
    const submitter = form.querySelector("button[type='submit'][data-loading-text]");
    if (!submitter) {
      return;
    }
    submitter.dataset.originalText = submitter.textContent;
    submitter.textContent = submitter.dataset.loadingText;
    submitter.disabled = true;
  });
});
