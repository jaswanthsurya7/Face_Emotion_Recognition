document.addEventListener("DOMContentLoaded", function () {
    const signupBtn = document.getElementById("signupBtn");

    if (signupBtn) {
        signupBtn.addEventListener("click", function (event) {
            event.preventDefault(); // Prevent default link behavior
            window.location.href = "dashboard.html"; // Redirect to the dashboard page
        });
    }
});
