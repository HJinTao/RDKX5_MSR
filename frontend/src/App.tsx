import { InspectorPanel } from "./components/InspectorPanel";
import { TopHeader } from "./components/TopHeader";
import { VisionMirrorStage } from "./components/VisionMirrorStage";
import { useWellnessStream } from "./hooks/useWellnessStream";

export function App() {
  const {
    snapshot,
    connection,
    report,
    reportLoading,
    reportError,
    recalibrating,
    generateReport,
    recalibrateBaseline,
    switchScenario,
  } = useWellnessStream();

  return (
    <div className="flex min-h-screen flex-col bg-[var(--bg-surface)] lg:h-screen lg:overflow-hidden">
      <TopHeader
        snapshot={snapshot}
        connection={connection}
        recalibrating={recalibrating}
        onRecalibrate={() => void recalibrateBaseline()}
      />

      <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[minmax(0,1.45fr)_minmax(380px,1fr)]">
        <VisionMirrorStage
          snapshot={snapshot}
          onSwitchScenario={(sc) => void switchScenario(sc)}
        />
        <InspectorPanel
          snapshot={snapshot}
          report={report}
          reportLoading={reportLoading}
          reportError={reportError}
          onGenerateReport={() => void generateReport()}
        />
      </main>
    </div>
  );
}

export default App;
