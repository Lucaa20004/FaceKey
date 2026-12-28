import { LinkButton, Page } from '../components/ui'

/** Start page: what FaceKey does and where to go. */
export function HomePage() {
  return (
    <Page title="Confirm important actions with your face, live">
      <p className="text-lg text-slate-300">
        FaceKey recognizes your face and then asks for three facial actions in a random order. A
        photo or a recorded video cannot follow instructions it did not expect.
      </p>
      <div className="flex flex-wrap items-center gap-4">
        <LinkButton href="#/enroll">Set up FaceKey</LinkButton>
        <a href="#/bank" className="font-medium text-sky-300 underline underline-offset-4">
          Try it in the demo bank
        </a>
      </div>
    </Page>
  )
}
