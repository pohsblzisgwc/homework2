from testabc import browser_tools
import time


if __name__ == "__main__":
    driver = browser_tools.create_chrome_driver(
        headless=False,
        window_width=1365,
        window_height=900,
        user_agent=None,
    )
    browser_tools.inject_chromium_startup_script(driver)
    print(driver.execute_script("return window.__openclawPreloadedArray__"))
    driver.get("https://intoli.com/blog/not-possible-to-block-chrome-headless/chrome-headless-test.html")
    time.sleep(50000)
